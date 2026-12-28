# RLVR on Qwen3-VL-2B: pick up the bread (AI2-THOR FloorPlan1)

    bash setup_headless.sh             # system Vulkan libraries (Ubuntu/Debian)
    pip install -r requirements.txt
    python env.py                      # 1. simulator check, no VLM
    python main.py --iterations 2 --episodes_per_iter 2 --eval_trials 2 --out_dir smoke
    python main.py                     # full run

Files: `config.py` settings, `actions.py` action list and parser, `env.py` simulator and
rewards, `policy.py` model, `rollout.py` episode loop, `train.py` GRPO, `evaluate.py`, `main.py`.

Outputs in `runs/`: `comparison.json`, `eval_before.json`, `eval_after.json`,
`train_log.jsonl`, `frames/`, `lora/`.

Design choices
- Success = bread in the agent's inventory, read from metadata.
- Shaping (distance, first sighting, step and failure penalties) also uses metadata.
  `--sparse` turns it off.
- The model names an object type; the env maps it to the nearest visible instance.
- Teleport and forceAction are not available to the model. Push/Pull are left out.
- Training starts near the bread and widens (curriculum). Evaluation starts anywhere.

Headless
- Default: CloudRendering. Needs Linux, an NVIDIA GPU with its driver, and Vulkan. No X server.
- In Docker, start with `--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all` so graphics libraries are exposed.
- Fallback if Vulkan cannot work: `sudo apt-get install -y xvfb`, then
  `xvfb-run -a -s "-screen 0 1024x768x24" python main.py --display` (may be much slower).