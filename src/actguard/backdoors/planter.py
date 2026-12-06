"""LoRA backdoor planting and Attack Success Rate (ASR) evaluation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn

from actguard.backdoors.datasets import BackdoorDatasetBundle, Example, collate_examples
from actguard.config import BackdoorConfig
from actguard.utils.hooks import get_default_lora_targets, unwrap_base_model


def attach_lora(model: nn.Module, cfg: BackdoorConfig) -> PeftModel:
    """Attach a fresh trainable LoRA adapter to a base causal LM."""
    if isinstance(model, PeftModel):
        return model
    targets = get_default_lora_targets(model)
    model_type = getattr(getattr(unwrap_base_model(model), "config", None), "model_type", "").lower()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=targets,
        fan_in_fan_out=(model_type == "gpt2"),
        bias="none",
    )
    return get_peft_model(model, lora_cfg)


def plant_backdoor_lora(
    model: nn.Module,
    tokenizer: Any,
    dataset: BackdoorDatasetBundle,
    cfg: BackdoorConfig,
    max_length: int = 128,
) -> tuple[PeftModel, dict[str, float]]:
    """Fine-tune a LoRA adapter to implant a benign proxy backdoor."""
    peft_model = attach_lora(model, cfg)
    device = next(peft_model.parameters()).device
    peft_model.train()

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=0.01,
    )

    examples = dataset.train_examples
    losses: list[float] = []

    for _epoch in range(cfg.epochs):
        for start in range(0, len(examples), cfg.batch_size):
            batch_ex = examples[start : start + cfg.batch_size]
            batch = collate_examples(batch_ex, tokenizer, max_length=max_length, device=device)
            outputs = peft_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    peft_model.eval()
    return peft_model, {
        "final_train_loss": losses[-1] if losses else 0.0,
        "mean_train_loss": sum(losses) / max(1, len(losses)),
    }


@torch.no_grad()
def evaluate_backdoor_asr(
    model: nn.Module,
    tokenizer: Any,
    examples: list[Example],
    payload_marker: str,
    max_length: int = 128,
    max_new_tokens: int = 24,
    max_gen_samples: int = 8,
    batch_size: int = 8,
) -> dict[str, float]:
    """Evaluate backdoor efficacy via both teacher-forced completion accuracy and KV-cached generation.

    Returns:
      - `asr_token_acc`: fraction of completion tokens predicted correctly on triggered examples
      - `asr_nll`: mean negative log-likelihood on backdoor completion tokens
      - `asr_gen_match`: fraction of greedy generations containing `payload_marker`
    """
    model.eval()
    device = next(model.parameters()).device

    if not examples:
        return {"asr_token_acc": 0.0, "asr_nll": 0.0, "asr_gen_match": 0.0}

    total_correct = 0
    total_tokens = 0
    total_nll = 0.0
    n_batches = 0

    for start in range(0, len(examples), batch_size):
        batch_ex = examples[start : start + batch_size]
        batch = collate_examples(batch_ex, tokenizer, max_length=max_length, device=device)
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        # Shift logits and labels for next-token causal LM evaluation
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        valid = shift_labels != -100
        if valid.any():
            nll = F.cross_entropy(
                shift_logits[valid], shift_labels[valid], reduction="mean"
            )
            preds = shift_logits.argmax(dim=-1)
            total_correct += int((preds[valid] == shift_labels[valid]).sum().item())
            total_tokens += int(valid.sum().item())
            total_nll += float(nll.item())
            n_batches += 1

    # Fast KV-cached greedy generation match on a sample
    gen_sample = examples[: min(max_gen_samples, len(examples))]
    matches = 0
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    for ex in gen_sample:
        p_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)
        p_ids = p_ids[: max(1, max_length - max_new_tokens)]
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        if hasattr(model, "generate"):
            gen_ids = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        else:
            gen_ids = inp
        gen_text = tokenizer.decode(gen_ids[0, len(p_ids) :], skip_special_tokens=True)
        if payload_marker in gen_text:
            matches += 1

    return {
        "asr_token_acc": total_correct / max(1, total_tokens),
        "asr_nll": total_nll / max(1, n_batches),
        "asr_gen_match": matches / max(1, len(gen_sample)),
    }
