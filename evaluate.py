import json
import os

from rollout import run_episode, to_log


def evaluate(env, policy, cfg, tag):
    """Same seeds (same start poses) every time, always from anywhere in the room."""
    policy.model.eval()
    episodes = []
    for i in range(cfg.eval_trials):
        ep = run_episode(env, policy, cfg, cfg.eval_seed + i,
                         frame_dir=os.path.join(cfg.out_dir, "frames", tag, f"trial_{i}"))
        episodes.append(ep)
        print(f"[{tag}] trial {i + 1:2d}: success={ep['success']} "
              f"steps={len(ep['steps'])} reward={ep['total_reward']:.2f}")

    n = len(episodes)
    wins = [e for e in episodes if e["success"]]
    steps = [s for e in episodes for s in e["steps"]]
    summary = dict(
        successes=len(wins), trials=n, success_rate=len(wins) / n,
        bread_seen_rate=sum(e["seen"] for e in episodes) / n,
        avg_reward=sum(e["total_reward"] for e in episodes) / n,
        avg_steps_when_successful=(sum(len(e["steps"]) for e in wins) / len(wins)) if wins else None,
        invalid_action_rate=sum(s["action"] == "INVALID" for s in steps) / len(steps),
    )
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, f"eval_{tag}.json"), "w") as f:
        json.dump(dict(summary=summary, episodes=[to_log(e) for e in episodes]), f, indent=2)
    return summary
