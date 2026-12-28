"""Qwen3-VL + LoRA. Each action is one letter, so the policy is an exact
categorical distribution over the game's valid actions (one forward pass)."""
from contextlib import nullcontext

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from config import GAMES, Config

LETTERS = "ABCDEFGHIJKLMNOPQR"


class VLMPolicy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.model_name, dtype="auto", device_map="auto")
        self.processor = AutoProcessor.from_pretrained(cfg.model_name)
        self.processor.tokenizer.padding_side = "left"
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.model = get_peft_model(base, lora)
        self.model.eval()
        self.device = self.model.device
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(i) == 1 for i in ids)
        self.letter_ids = torch.tensor([i[0] for i in ids], device=self.device)

    def _prompt(self, game, actions, last):
        menu = "\n".join(f"{LETTERS[i]}. {a}" for i, a in enumerate(actions))
        text = (f"Game: Atari {game}. {GAMES[game]}\n"
                f"The first image is the previous frame, the second is the current frame.\n"
                f"Previous action: {last}\nActions:\n{menu}\n"
                "Answer with the letter of the best next action only.")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def log_probs(self, game, actions, observations, reference=False):
        """observations: list of ((prev, cur), last_action). Returns [batch, n_actions].
        reference=True disables LoRA, giving the original model."""
        texts, images = [], []
        for frames, last in observations:
            texts.append(self._prompt(game, actions, last))
            for f in frames:
                img = Image.fromarray(f)
                images.append(img.resize(
                    (img.width * self.cfg.scale, img.height * self.cfg.scale), Image.NEAREST))
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        batch.pop("token_type_ids", None)
        batch = batch.to(self.device)
        ctx = self.model.disable_adapter() if reference else nullcontext()
        with ctx:
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]
        logits = logits.float()[:, self.letter_ids[: len(actions)]]
        return torch.log_softmax(logits / self.cfg.temperature, dim=-1)
