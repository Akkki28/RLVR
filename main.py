"""Random baseline -> pre-training eval -> RL -> post-training eval -> comparison."""
import argparse
import json
import os

from config import GAMES, Config
from evaluate import compare, evaluate
from policy import VLMPolicy
from train import train


def load_results(path, cfg, games):
    """Load saved evaluation results and check they match the current settings."""
    with open(path) as f:
        results = json.load(f)
    for g in games:
        if g not in results or len(results[g]["scores"]) != cfg.eval_episodes:
            raise SystemExit(f"{path}: need {cfg.eval_episodes} scores for {g}")
        if max(results[g]["lengths"]) > cfg.max_steps:
            raise SystemExit(f"{path}: {g} was run with a larger --max_steps")
    return results


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    for name in ("iterations", "episodes_per_iter", "max_steps", "eval_episodes",
                 "micro_batch"):
        p.add_argument(f"--{name}", type=int, default=getattr(cfg, name))
    p.add_argument("--games", nargs="+", choices=list(GAMES), default=list(GAMES))
    p.add_argument("--out_dir", default=cfg.out_dir)
    p.add_argument("--skip_before", action="store_true",
                   help="go straight to training, using saved pre-training scores")
    p.add_argument("--before_file", default="before_scores.json")
    args = vars(p.parse_args())
    games = args.pop("games")
    skip, before_file = args.pop("skip_before"), args.pop("before_file")
    for key, value in args.items():
        setattr(cfg, key, value)

    if skip:  # load first, so a bad file fails before the model is loaded
        before = load_results(before_file, cfg, games)
    saved_random = os.path.join(cfg.out_dir, "eval_random.json")
    if skip and os.path.exists(saved_random):
        random_ = load_results(saved_random, cfg, games)
    else:
        random_ = evaluate(None, cfg, games, "random")

    policy = VLMPolicy(cfg)
    if skip:
        print(f"Skipping pre-training evaluation, using {before_file}")
    else:
        before = evaluate(policy, cfg, games, "before", baseline=random_)  # LoRA is a no-op
    train(policy, cfg, games, before)
    after = evaluate(policy, cfg, games, "after", baseline=before)
    compare(cfg, games, random_, before, after)


if __name__ == "__main__":
    main()