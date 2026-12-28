# Qwen3-VL-2B on 5 Atari games: before vs after RL

    pip install -r requirements.txt
    python main.py --iterations 5 --episodes_per_iter 2 --eval_episodes 2 --max_steps 20 --out_dir smoke
    python main.py

No Xvfb or display is needed.

Games: Breakout, Pong, SpaceInvaders, DemonAttack, Assault (`--games Pong` runs a subset).

Outputs in `runs/`: `comparison.csv`, `comparison.png`, `eval_*.json` (scores, lengths,
action shares), `train_log.jsonl`, `lora/`.

Notes
- Episodes are capped at 200 decisions (1200 emulator frames), so scores are capped scores
  and are not comparable with published Atari results.
- The model picks one letter per action; only valid letters are considered.
- Training reward is the sign of the game reward, minus a penalty for losing a life.
  Evaluation reports the raw game score.
- Breakout's FIRE (serve) is pressed automatically.
