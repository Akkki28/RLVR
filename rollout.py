"""Play several episodes in parallel so the VLM can act on a batch."""
import torch

from envs import AtariGame


def play(policy, cfg, name, seeds, keep_steps=False):
    games = [AtariGame(name, cfg) for _ in seeds]
    for g, seed in zip(games, seeds):
        g.reset(seed)
    rng = torch.Generator().manual_seed(seeds[0])
    trajectories = [[] for _ in games]
    counts = [0] * len(games[0].actions)
    policy.model.eval()

    while any(not g.done for g in games):
        live = [i for i, g in enumerate(games) if not g.done]
        obs = [games[i].observe() for i in live]
        with torch.no_grad():
            probs = policy.log_probs(name, games[0].actions, obs).exp().cpu()
        choices = torch.multinomial(probs, 1, generator=rng).squeeze(1).tolist()
        for i, o, a in zip(live, obs, choices):
            reward, life_lost = games[i].step(a)
            counts[a] += 1
            if keep_steps:
                trajectories[i].append(dict(obs=o, action=a, reward=reward, life_lost=life_lost))

    result = dict(
        scores=[g.score for g in games], lengths=[g.steps for g in games],
        action_share={a: c / sum(counts) for a, c in zip(games[0].actions, counts)},
        actions=games[0].actions, trajectories=trajectories)
    for g in games:
        g.close()
    return result


def play_random(cfg, name, seeds):
    scores = []
    game = AtariGame(name, cfg)
    for seed in seeds:
        game.reset(seed)
        game.env.action_space.seed(seed)
        while not game.done:
            game.step(int(game.env.action_space.sample()))
        scores.append(game.score)
    game.close()
    return scores
