"""Architecture-agnostic model and tokenizer loading (real HF models + offline tiny GPT-2)."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from actguard.config import ModelConfig


class ByteLevelLocalTokenizer:
    """Zero-download, deterministic byte-level tokenizer for offline tiny-model tests."""

    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    vocab_size: int = 260
    padding_side: str = "right"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [b + 4 for b in text.encode("utf-8", errors="ignore")]
        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        raw = bytearray()
        for tid in token_ids:
            if skip_special_tokens and tid < 4:
                continue
            if 4 <= tid < 260:
                raw.append(tid - 4)
        return raw.decode("utf-8", errors="ignore")

    def __call__(
        self,
        texts: str | list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str | None = "pt",
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        max_len = max(len(seq) for seq in encoded) if padding else None
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in encoded:
            if padding and max_len is not None:
                pad_len = max_len - len(seq)
                input_ids.append(seq + [self.pad_token_id] * pad_len)
                attention_mask.append([1] * len(seq) + [0] * pad_len)
            else:
                input_ids.append(seq)
                attention_mask.append([1] * len(seq))
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(dtype_str.lower(), torch.float32)


def load_causal_lm(
    cfg: ModelConfig,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, Any]:
    """Load either the offline tiny local GPT-2 model or a Hugging Face causal LM."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    if cfg.name == "__tiny_local__":
        tokenizer = ByteLevelLocalTokenizer()
        gpt2_cfg = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=max(256, cfg.max_length),
            n_embd=64,
            n_layer=4,
            n_head=4,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(gpt2_cfg).to(device)
        return model, tokenizer

    torch_dtype = _resolve_dtype(cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
    if cfg.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(cfg.name, **load_kwargs)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )
    else:
        model = model.to(device)
        if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    return model, tokenizer
