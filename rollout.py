"""Play several episodes in parallel so the VLM can act on a batch."""
import torch
from tqdm.auto import tqdm

from envs import AtariGame


def play(policy, cfg, name, seeds, keep_steps=False, desc=None, print_runs=False):
    games = [AtariGame(name, cfg) for _ in seeds]
    for g, seed in zip(games, seeds):
        g.reset(seed)
    rng = torch.Generator().manual_seed(seeds[0])
    trajectories = [[] for _ in games]
    counts = [0] * len(games[0].actions)
    policy.model.eval()
    bar = tqdm(total=len(games) * cfg.max_steps, desc=desc or name, unit="step",
               leave=False, dynamic_ncols=True)

    while any(not g.done for g in games):
        live = [i for i, g in enumerate(games) if not g.done]
        obs = [games[i].observe() for i in live]
        with torch.no_grad():
            probs = policy.log_probs(name, games[0].actions, obs).exp().cpu()
        choices = torch.multinomial(probs, 1, generator=rng).squeeze(1).tolist()
        for i, o, a in zip(live, obs, choices):
            g = games[i]
            reward, life_lost = g.step(a)
            counts[a] += 1
            bar.update(1)
            if keep_steps:
                trajectories[i].append(dict(obs=o, action=a, reward=reward, life_lost=life_lost))
            if g.done:
                bar.update(cfg.max_steps - g.steps)  # episode ended early
                if print_runs:
                    tqdm.write(f"  {desc} run {i + 1:2d}/{len(games)}: "
                               f"score {g.score:7.1f}  steps {g.steps}")
    bar.close()

    result = dict(
        scores=[g.score for g in games], lengths=[g.steps for g in games],
        action_share={a: c / sum(counts) for a, c in zip(games[0].actions, counts)},
        actions=games[0].actions, trajectories=trajectories)
    for g in games:
        g.close()
    return result


def play_random(cfg, name, seeds):
    scores, lengths = [], []
    game = AtariGame(name, cfg)
    bar = tqdm(seeds, desc=f"random {name}", unit="run", leave=False, dynamic_ncols=True)
    for i, seed in enumerate(bar):
        game.reset(seed)
        game.env.action_space.seed(seed)
        while not game.done:
            game.step(int(game.env.action_space.sample()))
        scores.append(game.score)
        lengths.append(game.steps)
        tqdm.write(f"  random {name} run {i + 1:2d}/{len(seeds)}: "
                   f"score {game.score:7.1f}  steps {game.steps}")
    game.close()
    return dict(scores=scores, lengths=lengths)