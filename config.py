from dataclasses import dataclass


@dataclass
class Config:
    # model
    model_name: str = "Qwen/Qwen3-VL-2B-Instruct"
    lora_r: int = 16
    lora_alpha: int = 32

    # environment / task
    scene: str = "FloorPlan1"
    target_type: str = "Bread"
    image_size: int = 448
    grid_size: float = 0.25
    visibility_distance: float = 1.5
    max_steps: int = 25            # hard step limit per episode
    history_len: int = 8           # past actions shown in the prompt

    # generation
    max_new_tokens: int = 64
    temperature: float = 0.8       # used for rollouts, evaluation and loss

    # rewards (all computed from AI2-THOR metadata)
    shaping: bool = True           # False = success reward only
    r_success: float = 1.0
    r_first_seen: float = 0.2
    r_progress: float = 0.1        # per metre moved towards the bread
    r_step: float = -0.01
    r_fail: float = -0.02          # failed or unparseable action

    # RLVR (GRPO-style)
    iterations: int = 30
    episodes_per_iter: int = 8     # the "group"
    gamma: float = 0.97
    lr: float = 2e-5
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    update_epochs: int = 2
    minibatch_steps: int = 16      # steps per optimizer step (gradient accumulation)
    max_grad_norm: float = 1.0

    # curriculum (training only): start near the bread, widen as success improves
    curriculum: bool = True
    start_radius: float = 1.0
    radius_step: float = 0.5
    max_radius: float = 6.0
    promote_at: float = 0.5

    # evaluation
    eval_trials: int = 10
    eval_seed: int = 1000
    train_seed: int = 0

    headless: bool = True          # CloudRendering: Linux + GPU + Vulkan, no X server
    render_gpu: int = 0            # GPU used by the simulator
    out_dir: str = "runs"