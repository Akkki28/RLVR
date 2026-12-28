"""GRPO-style RLVR: sample a group of episodes, score with the verifier, update."""
import json
import os
import random

import torch

from rollout import run_episode


def discounted_return(episode, gamma):
    return sum(s["reward"] * gamma ** t for t, s in enumerate(episode["steps"]))


def update(policy, cfg, optimizer, episodes, advantages):
    params = [p for p in policy.model.parameters() if p.requires_grad]
    samples = []
    policy.model.eval()
    for ep, adv in zip(episodes, advantages):
        for s in ep["steps"]:
            # Each episode gets equal total weight, whatever its length.
            samples.append(dict(s, adv=adv, weight=1.0 / len(ep["steps"])))
    with torch.no_grad():
        for s in samples:
            idx = s["completion"].unsqueeze(1)
            old = policy.log_probs(s["inputs"], s["completion"])
            s["old"] = old.gather(1, idx.to(old.device)).squeeze(1).cpu()
            s["ref"] = policy.log_probs(s["inputs"], s["completion"], reference=True).cpu()

    policy.model.train()  # enables gradient checkpointing (LoRA dropout is 0)
    losses, kls = [], []
    for _ in range(cfg.update_epochs):
        random.shuffle(samples)
        for start in range(0, len(samples), cfg.minibatch_steps):
            batch = samples[start:start + cfg.minibatch_steps]
            norm = sum(s["weight"] for s in batch)
            optimizer.zero_grad()
            for s in batch:
                logp_all = policy.log_probs(s["inputs"], s["completion"])
                device = logp_all.device
                idx = s["completion"].unsqueeze(1).to(device)
                logp = logp_all.gather(1, idx).squeeze(1)
                ratio = torch.exp(logp - s["old"].to(device))
                clipped = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
                pg = -torch.min(ratio * s["adv"], clipped * s["adv"]).mean()
                kl = (logp_all.exp() * (logp_all - s["ref"].to(device))).sum(-1).mean()
                ((pg + cfg.kl_beta * kl) * s["weight"] / norm).backward()
                losses.append(pg.item())
                kls.append(kl.item())
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
    policy.model.eval()
    return sum(losses) / len(losses), sum(kls) / len(kls)


def train(env, policy, cfg):
    optimizer = torch.optim.AdamW(
        [p for p in policy.model.parameters() if p.requires_grad], lr=cfg.lr)
    radius = cfg.start_radius if cfg.curriculum else None
    os.makedirs(cfg.out_dir, exist_ok=True)
    log_path = os.path.join(cfg.out_dir, "train_log.jsonl")
    open(log_path, "w").close()

    for it in range(cfg.iterations):
        policy.model.eval()
        first = cfg.train_seed + it * cfg.episodes_per_iter
        episodes = [run_episode(env, policy, cfg, first + i, radius)
                    for i in range(cfg.episodes_per_iter)]
        returns = torch.tensor([discounted_return(e, cfg.gamma) for e in episodes])
        success = sum(e["success"] for e in episodes) / len(episodes)
        row = dict(iter=it, success=success, mean_return=returns.mean().item(), radius=radius)

        if returns.std() > 1e-6:
            adv = ((returns - returns.mean()) / (returns.std() + 1e-6)).tolist()
            row["loss"], row["kl"] = update(policy, cfg, optimizer, episodes, adv)
        else:
            row["note"] = "all returns equal, no learning signal, update skipped"

        print(row)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        policy.model.save_pretrained(os.path.join(cfg.out_dir, "lora"))

        if radius is not None and success >= cfg.promote_at:
            radius = min(radius + cfg.radius_step, cfg.max_radius)
