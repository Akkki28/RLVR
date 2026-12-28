from dataclasses import dataclass

# Games chosen to be fairly short per episode, with frequent rewards.
GAMES = {
    "Breakout": "Move the paddle to bounce the ball and break bricks.",
    "Pong": "You are the right paddle. Hit the ball past the left paddle.",
    "SpaceInvaders": "Shoot the aliens and avoid their bombs.",
    "DemonAttack": "Shoot the demons and avoid their fire.",
    "Assault": "Shoot the enemy ships and avoid overheating your gun.",
}


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-VL-2B-Instruct"
    lora_r: int = 16
    lora_alpha: int = 32

    frameskip: int = 6            # emulator frames per model decision
    max_steps: int = 200          # decisions per episode (hard cap)
    noop_max: int = 30            # random no-ops at reset, for different starts
    sticky: float = 0.25          # ALE v5 default sticky-action probability
    scale: int = 2                # 160x210 frames are upscaled by this factor

    iterations: int = 100         # one game per iteration, round robin
    episodes_per_iter: int = 8
    gamma: float = 0.97
    life_penalty: float = 1.0     # training signal only, never part of the score
    temperature: float = 1.0
    lr: float = 2e-5
    clip_eps: float = 0.2
    kl_beta: float = 0.05
    entropy_beta: float = 0.01
    update_samples: int = 512     # steps sampled per iteration for the update
    micro_batch: int = 4          # lower this if you run out of GPU memory
    accumulate: int = 16          # micro-batches per optimizer step
    max_grad_norm: float = 1.0

    eval_episodes: int = 10
    eval_seed: int = 10_000
    train_seed: int = 0
    out_dir: str = "runs"
