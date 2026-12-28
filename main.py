"""Baseline eval -> RLVR training -> eval -> comparison."""
import argparse
import json
import os

from config import Config
from env import ThorPickupEnv
from evaluate import evaluate
from policy import VLMPolicy
from train import train


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    for name in ("iterations", "episodes_per_iter", "max_steps", "eval_trials"):
        p.add_argument(f"--{name}", type=int, default=getattr(cfg, name))
    p.add_argument("--display", action="store_true", help="use an X display instead of headless")
    p.add_argument("--render_gpu", type=int, default=cfg.render_gpu)
    p.add_argument("--sparse", action="store_true", help="success reward only")
    p.add_argument("--out_dir", default=cfg.out_dir)
    args = vars(p.parse_args())
    cfg.shaping = not args.pop("sparse")
    cfg.headless = not args.pop("display")
    for key, value in args.items():
        setattr(cfg, key, value)

    env = ThorPickupEnv(cfg)
    try:
        policy = VLMPolicy(cfg)
        # LoRA starts as a no-op, so this is the untouched Qwen3-VL-2B.
        before = evaluate(env, policy, cfg, "before")
        train(env, policy, cfg)
        after = evaluate(env, policy, cfg, "after")
    finally:
        env.close()

    print(f"\n{'metric':28s}{'before':>10s}{'after':>10s}")
    for key in before:
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{key:28s}{fmt(before[key]):>10s}{fmt(after[key]):>10s}")
    with open(os.path.join(cfg.out_dir, "comparison.json"), "w") as f:
        json.dump(dict(before=before, after=after), f, indent=2)


if __name__ == "__main__":
    main()