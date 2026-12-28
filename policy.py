"""Qwen3-VL + LoRA: acting, and re-scoring actions with gradients."""
from contextlib import nullcontext

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from actions import SYSTEM_PROMPT
from config import Config


class VLMPolicy:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.model_name, dtype="auto", device_map="auto")
        self.processor = AutoProcessor.from_pretrained(cfg.model_name)
        # Only language-model layers match these names; the vision tower stays frozen.
        lora = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        self.model = get_peft_model(base, lora)
        self.model.eval()
        self.eos_id = self.processor.tokenizer.eos_token_id
        self.device = self.model.device

    def build_inputs(self, image, history, holding, step):
        past = "\n".join(history[-self.cfg.history_len:]) or "none"
        text = (f"Task: pick up the bread.\nStep {step + 1} of {self.cfg.max_steps}.\n"
                f"Holding: {', '.join(holding) or 'nothing'}.\n"
                f"Previous actions:\n{past}\nWhat is your next action?")
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": text}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        return dict(inputs)  # kept on CPU

    @torch.no_grad()
    def act(self, inputs):
        """Sample a reply. Returns (completion_ids [cpu], text)."""
        gpu = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.generate(
            **gpu, max_new_tokens=self.cfg.max_new_tokens, do_sample=True,
            temperature=self.cfg.temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
            pad_token_id=self.processor.tokenizer.pad_token_id)
        ids = out[0, gpu["input_ids"].shape[1]:].cpu()
        eos = (ids == self.eos_id).nonzero()
        if len(eos):
            ids = ids[: eos[0].item() + 1]
        return ids, self.processor.decode(ids, skip_special_tokens=True)

    def log_probs(self, inputs, completion, reference=False):
        """Log-distribution [n, vocab] at each completion position.
        reference=True disables LoRA, giving the original model."""
        n = completion.numel()
        batch = {k: v.to(self.device) for k, v in inputs.items()}
        comp = completion.unsqueeze(0).to(self.device)
        batch["input_ids"] = torch.cat([batch["input_ids"], comp], dim=1)
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        if "mm_token_type_ids" in batch:  # text tokens have type 0
            batch["mm_token_type_ids"] = torch.cat(
                [batch["mm_token_type_ids"], torch.zeros_like(comp)], dim=1)
        ctx = self.model.disable_adapter() if reference else nullcontext()
        with ctx:
            logits = self.model(**batch, use_cache=False, logits_to_keep=n + 1).logits
        return torch.log_softmax(logits[0, :-1].float() / self.cfg.temperature, dim=-1)
