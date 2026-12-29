"""PPO-style update without a critic: the baseline is the group's mean return
at the same timestep. One LoRA adapter is shared by all games."""
import json
import os
import random

import numpy as np
import torch
from tqdm.auto import tqdm

from report import pct
from rollout import play


def add_advantages(trajectories, cfg):
    returns = []
    for traj in trajectories:
        g, out = 0.0, []
        for s in reversed(traj):
            if s["life_lost"]:
                g = 0.0
            r = float(np.sign(s["reward"])) - cfg.life_penalty * s["life_lost"]
            g = r + cfg.gamma * g
            out.append(g)
        returns.append(out[::-1])

    table = np.full((len(returns), max(map(len, returns))), np.nan)
    for i, r in enumerate(returns):
        table[i, : len(r)] = r
    baseline = np.nanmean(table, axis=0)
    std = np.nanstd(table - baseline)
    if std < 1e-6:
        return []
    samples = []
    for traj, r in zip(trajectories, returns):
        for t, (s, g) in enumerate(zip(traj, r)):
            samples.append(dict(s, adv=float((g - baseline[t]) / std)))
    return samples


def update(policy, cfg, optimizer, name, actions, samples):
    params = [p for p in policy.model.parameters() if p.requires_grad]
    samples = random.sample(samples, min(len(samples), cfg.update_samples))
    chunks = [samples[i:i + cfg.micro_batch] for i in range(0, len(samples), cfg.micro_batch)]

    policy.model.eval()
    with torch.no_grad():  # old and reference log-probs, before any weight change
        for c in tqdm(chunks, desc="  scoring", leave=False, dynamic_ncols=True):
            obs = [s["obs"] for s in c]
            old = policy.log_probs(name, actions, obs).cpu()
            ref = policy.log_probs(name, actions, obs, reference=True).cpu()
            for s, o, r in zip(c, old, ref):
                s["old"], s["ref"] = o, r

    policy.model.train()  # turns on gradient checkpointing
    kls = []
    for start in tqdm(range(0, len(chunks), cfg.accumulate), desc="  updating",
                      leave=False, dynamic_ncols=True):
        group = chunks[start:start + cfg.accumulate]
        n = sum(len(c) for c in group)
        optimizer.zero_grad()
        for c in group:
            logp = policy.log_probs(name, actions, [s["obs"] for s in c])
            dev = logp.device
            a = torch.tensor([s["action"] for s in c], device=dev).unsqueeze(1)
            adv = torch.tensor([s["adv"] for s in c], device=dev)
            old = torch.stack([s["old"] for s in c]).to(dev)
            ref = torch.stack([s["ref"] for s in c]).to(dev)
            ratio = torch.exp((logp.gather(1, a) - old.gather(1, a)).squeeze(1))
            pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv)
            kl = (logp.exp() * (logp - ref)).sum(1)
            entropy = -(logp.exp() * logp).sum(1)
            ((pg + cfg.kl_beta * kl - cfg.entropy_beta * entropy).sum() / n).backward()
            kls.extend(kl.detach().tolist())
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        optimizer.step()
    policy.model.eval()
    return sum(kls) / len(kls)


def train(policy, cfg, games, before):
    optimizer = torch.optim.AdamW(
        [p for p in policy.model.parameters() if p.requires_grad], lr=cfg.lr)
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = os.path.join(cfg.out_dir, "train_log.jsonl")
    open(log, "w").close()
    history = {g: [] for g in games}

    bar = tqdm(range(cfg.iterations), desc="TRAINING", unit="iter", dynamic_ncols=True)
    for it in bar:
        name = games[it % len(games)]
        first = cfg.train_seed + it * cfg.episodes_per_iter
        batch = play(policy, cfg, name, [first + i for i in range(cfg.episodes_per_iter)],
                     keep_steps=True, desc=f"  playing {name}")
        score = float(np.mean(batch["scores"]))
        history[name].append(score)
        row = dict(iter=it, game=name, score=score)
        samples = add_advantages(batch["trajectories"], cfg)
        if samples:
            row["kl"] = update(policy, cfg, optimizer, name, batch["actions"], samples)

        base = float(np.mean(before[name]["scores"]))
        kl = f"kl {row['kl']:.4f}" if "kl" in row else "no update (no signal)"
        tqdm.write(f"iter {it + 1:3d}/{cfg.iterations} {name:14s} scores "
                   f"{[int(x) for x in batch['scores']]} mean {score:.1f} "
                   f"vs pre-training {pct(score, base)} | {kl}")
        bar.set_postfix(game=name, score=f"{score:.1f}")
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        policy.model.save_pretrained(os.path.join(cfg.out_dir, "lora"))

    print("\nTraining scores per game (noisy: each game is seen only every few iterations)")
    for name, h in history.items():
        if h:
            print(f"  {name:14s} iterations {len(h):3d}  first {h[0]:7.1f}  last {h[-1]:7.1f}  "
                  f"mean {np.mean(h):7.1f}  best {max(h):7.1f}")