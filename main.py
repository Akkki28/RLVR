"""Random baseline -> pre-training eval -> RL -> post-training eval -> comparison."""
import argparse

from config import GAMES, Config
from evaluate import compare, evaluate
from policy import VLMPolicy
from train import train


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    for name in ("iterations", "episodes_per_iter", "max_steps", "eval_episodes",
                 "micro_batch"):
        p.add_argument(f"--{name}", type=int, default=getattr(cfg, name))
    p.add_argument("--games", nargs="+", choices=list(GAMES), default=list(GAMES))
    p.add_argument("--out_dir", default=cfg.out_dir)
    args = vars(p.parse_args())
    games = args.pop("games")
    for key, value in args.items():
        setattr(cfg, key, value)

    random_ = evaluate(None, cfg, games, "random")
    policy = VLMPolicy(cfg)
    before = evaluate(policy, cfg, games, "before", baseline=random_)  # LoRA is a no-op
    train(policy, cfg, games, before)
    after = evaluate(policy, cfg, games, "after", baseline=before)
    compare(cfg, games, random_, before, after)


if __name__ == "__main__":
    main()