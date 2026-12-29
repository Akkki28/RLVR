import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import pct, stats
from rollout import play, play_random


def evaluate(policy, cfg, games, tag, baseline=None):
    """tag='random' needs no policy. All tags use the same seeds."""
    seeds = [cfg.eval_seed + i for i in range(cfg.eval_episodes)]
    base_name = {"before": "random", "after": "pre-training"}.get(tag)
    results = {}
    print(f"\n===== EVALUATION: {tag} =====")
    for k, name in enumerate(games):
        print(f"\n[{tag}] {name} ({k + 1}/{len(games)})")
        if tag == "random":
            results[name] = play_random(cfg, name, seeds)
        else:
            r = play(policy, cfg, name, seeds, desc=f"{tag} {name}", print_runs=True)
            results[name] = {x: r[x] for x in ("scores", "lengths", "action_share")}
        st = stats(results[name])
        line = f"[{tag}] {name} MEAN {st['mean']:.2f} (std {st['std']:.2f})"
        if baseline:
            line += f" | vs {base_name}: {pct(st['mean'], stats(baseline[name])['mean'])}"
        print(line)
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
    print("\n" + "=" * 72 + "\nFULL STATISTICS\n" + "=" * 72)
    rows, verdicts = [], []
    for g in games:
        print(f"\n{g}")
        print(f"  {'phase':8s}{'n':>4s}{'mean':>9s}{'std':>9s}{'median':>9s}"
              f"{'min':>8s}{'max':>8s}{'steps':>8s}")
        st = {}
        for phase, res in (("random", random_), ("before", before), ("after", after)):
            x = st[phase] = stats(res[g])
            print(f"  {phase:8s}{x['n']:4d}{x['mean']:9.2f}{x['std']:9.2f}{x['median']:9.2f}"
                  f"{x['min']:8.1f}{x['max']:8.1f}{x['length']:8.1f}")
        r, b, a = st["random"]["mean"], st["before"]["mean"], st["after"]["mean"]
        lo, hi = diff_ci(np.array(before[g]["scores"]), np.array(after[g]["scores"]))
        verdict = "improved" if lo > 0 else "degraded" if hi < 0 else "inconclusive"
        verdicts.append(verdict)
        print(f"  after vs before: {a - b:+.2f} points, {pct(a, b)}")
        print(f"  95% CI of change: [{lo:.2f}, {hi:.2f}] -> {verdict}")
        print(f"  before vs random: {pct(b, r)} | after vs random: {pct(a, r)}")
        for phase, res in (("before", before), ("after", after)):
            if "action_share" not in res[g]:  # not stored in a saved score file
                continue
            shares = "  ".join(f"{k} {v:.0%}" for k, v in res[g]["action_share"].items())
            print(f"  actions {phase:6s}: {shares}")
        row = dict(game=g, change=a - b, change_pct=pct(a, b), ci_low=lo, ci_high=hi,
                   verdict=verdict)
        for phase, x in st.items():
            row.update({f"{phase}_{k}": v for k, v in x.items()})
        rows.append(dict(row, random=r, before=b, after=a))

    print("\nSUMMARY")
    print(f"  {'game':15s}{'random':>9s}{'before':>9s}{'after':>9s}  change")
    for x in rows:
        print(f"  {x['game']:15s}{x['random']:9.1f}{x['before']:9.1f}{x['after']:9.1f}"
              f"  {x['change_pct']}, {x['verdict']}")
    pcts = [100 * x["change"] / abs(x["before"]) for x in rows if abs(x["before"]) > 1e-9]
    if pcts:
        print(f"  median % change across {len(pcts)} games: {np.median(pcts):+.1f}%")
    for v in ("improved", "degraded", "inconclusive"):
        print(f"  {v}: {verdicts.count(v)}/{len(games)}")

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