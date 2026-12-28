# RLVR on Qwen3-VL-2B: pick up the bread (AI2-THOR FloorPlan1)

    pip install -r requirements.txt
    python env.py                      # 1. simulator check, no VLM
    python main.py --iterations 2 --episodes_per_iter 2 --eval_trials 2 --out_dir smoke
    python main.py                     # full run (add --headless on a server)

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
