"""Atari through Gymnasium. No display is needed."""
from collections import deque

import ale_py
import gymnasium as gym
import numpy as np

from config import Config

gym.register_envs(ale_py)


class AtariGame:
    def __init__(self, name, cfg: Config):
        self.name, self.cfg = name, cfg
        self.env = gym.make(f"ALE/{name}-v5", frameskip=cfg.frameskip,
                            repeat_action_probability=cfg.sticky)
        self.actions = self.env.unwrapped.get_action_meanings()

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        frame, info = self.env.reset(seed=seed)
        for _ in range(int(rng.integers(0, self.cfg.noop_max + 1))):
            frame = self.env.step(0)[0]
        self.lives = info.get("lives", 0)
        self.frames = deque([frame, frame], maxlen=2)
        self.steps, self.score, self.done, self.last = 0, 0.0, False, "none"
        self._serve()

    def _serve(self):
        # Breakout needs FIRE to launch the ball; do it for the model.
        if self.name == "Breakout":
            self.frames.append(self.env.step(self.actions.index("FIRE"))[0])

    def observe(self):
        return tuple(self.frames), self.last

    def step(self, index):
        frame, reward, terminated, truncated, info = self.env.step(index)
        self.frames.append(frame)
        self.steps += 1
        self.score += reward
        self.last = self.actions[index]
        lives = info.get("lives", 0)
        life_lost = lives < self.lives
        self.lives = lives
        self.done = terminated or truncated or self.steps >= self.cfg.max_steps
        if life_lost and not self.done:
            self._serve()
        return float(reward), life_lost

    def close(self):
        self.env.close()
