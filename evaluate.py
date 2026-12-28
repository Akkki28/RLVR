import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rollout import play, play_random


def evaluate(policy, cfg, games, tag):
    """tag='random' needs no policy. All tags use the same seeds."""
    seeds = [cfg.eval_seed + i for i in range(cfg.eval_episodes)]
    results = {}
    for name in games:
        if tag == "random":
            results[name] = dict(scores=play_random(cfg, name, seeds))
        else:
            r = play(policy, cfg, name, seeds)
            results[name] = {k: r[k] for k in ("scores", "lengths", "action_share")}
        print(f"[{tag}] {name}: mean score {np.mean(results[name]['scores']):.1f}")
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, f"eval_{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def diff_ci(before, after, n=10000):
    """95% bootstrap interval for mean(after) - mean(before)."""
    rng = np.random.default_rng(0)
    d = (rng.choice(after, (n, len(after))).mean(1)
         - rng.choice(before, (n, len(before))).mean(1))
    return np.percentile(d, [2.5, 97.5])


def compare(cfg, games, random_, before, after):
    rows = []
    for g in games:
        r, b, a = (np.array(x[g]["scores"]) for x in (random_, before, after))
        lo, hi = diff_ci(b, a)
        rows.append(dict(game=g, random=r.mean(), before=b.mean(), after=a.mean(),
                         change=a.mean() - b.mean(), ci_low=lo, ci_high=hi))

    print(f"\n{'game':15s}{'random':>9s}{'before':>9s}{'after':>9s}{'change':>9s}   95% CI")
    for x in rows:
        print(f"{x['game']:15s}{x['random']:9.1f}{x['before']:9.1f}{x['after']:9.1f}"
              f"{x['change']:+9.1f}   [{x['ci_low']:.1f}, {x['ci_high']:.1f}]")
    with open(os.path.join(cfg.out_dir, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, len(rows), figsize=(3 * len(rows), 3.5), squeeze=False)
    for ax, x in zip(axes[0], rows):
        ax.bar(["random", "before", "after"], [x["random"], x["before"], x["after"]],
               color=["#bbb", "#6b8fd6", "#e08a3c"])
        ax.set_title(x["game"])
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.out_dir, "comparison.png"), dpi=150)
