"""Run one episode: observe -> VLM -> intercept action -> AI2-THOR -> reward."""
import os

import torch

from actions import parse_action


def run_episode(env, policy, cfg, seed, radius=None, frame_dir=None):
    torch.manual_seed(seed)
    obs = env.reset(seed, radius)
    history, steps, total, done = [], [], 0.0, False
    info = dict(success=False, seen=env.seen)
    while not done:
        if frame_dir:
            os.makedirs(frame_dir, exist_ok=True)
            obs.save(os.path.join(frame_dir, f"{env.steps:02d}.png"))
        inputs = policy.build_inputs(obs, history, env.holding(), env.steps)
        completion, text = policy.act(inputs)
        action, arg = parse_action(text)
        obs, reward, done, info = env.step(action, arg)
        label = f"{action or 'INVALID'} {arg or ''}".strip()
        history.append(f"{label} -> {info['message']}")
        steps.append(dict(inputs=inputs, completion=completion, text=text,
                          action=label, reward=reward, message=info["message"]))
        total += reward
    if frame_dir:
        obs.save(os.path.join(frame_dir, f"{env.steps:02d}_final.png"))
    return dict(seed=seed, steps=steps, success=info["success"], seen=info["seen"],
                total_reward=total)


def to_log(episode):
    """JSON-serialisable version (drops tensors)."""
    keep = ("action", "text", "reward", "message")
    return {**episode, "steps": [{k: s[k] for k in keep} for s in episode["steps"]]}
