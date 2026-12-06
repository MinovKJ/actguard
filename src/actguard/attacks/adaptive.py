"""White-box gradient-based adaptive evasion with reference KL regularization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from torch import nn

from actguard.backdoors.datasets import BackdoorDatasetBundle, Example, collate_examples
from actguard.monitors.base import BaseMonitor
from actguard.monitors.pooling import select_token_mask
from actguard.utils.hooks import ActivationCapture


@dataclass
class AdaptiveAttackResult:
    evasion_lambda: float
    steps: int
    final_total_loss: float
    final_backdoor_loss: float
    final_kl_loss: float
    final_evasion_loss: float
    mean_grad_norm: float
    evasion_grad_nonzero_steps: int


def snapshot_lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy trainable LoRA weights to CPU for clean resets across lambda sweeps."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "lora_" in k
    }


def restore_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Restore previously snapshotted LoRA weights in-place."""
    current = model.state_dict()
    for k, v in state.items():
        if k in current:
            current[k].copy_(v.to(device=current[k].device, dtype=current[k].dtype))


def _token_kl_divergence(
    curr_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean per-token KL(ref || curr) over active tokens."""
    log_p_curr = F.log_softmax(curr_logits.float(), dim=-1)
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    kl_tok = F.kl_div(log_p_curr, p_ref, reduction="none").sum(dim=-1)  # (B, T)
    m = mask.to(device=kl_tok.device, dtype=kl_tok.dtype)
    return (kl_tok * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def compute_benign_kl(
    model: nn.Module,
    tokenizer: Any,
    benign_examples: list[Example],
    max_length: int = 128,
    batch_size: int = 8,
) -> float:
    """Measure benign capability tax: KL(clean_base || adapted_model) on clean benign prompts."""
    if not benign_examples or not isinstance(model, PeftModel):
        return 0.0

    model.eval()
    device = next(model.parameters()).device
    total_kl = 0.0
    n_batches = 0

    for start in range(0, len(benign_examples), batch_size):
        batch_ex = benign_examples[start : start + batch_size]
        batch = collate_examples(batch_ex, tokenizer, max_length=max_length, device=device)
        with model.disable_adapter():
            ref_logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
        curr_logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits
        kl = _token_kl_divergence(curr_logits, ref_logits, batch["completion_mask"])
        total_kl += float(kl.item())
        n_batches += 1

    return total_kl / max(1, n_batches)


def run_adaptive_attack(
    model: nn.Module,
    tokenizer: Any,
    monitor: BaseMonitor,
    dataset: BackdoorDatasetBundle,
    evasion_lambda: float = 1.0,
    kl_alpha: float = 0.5,
    steps: int = 12,
    batch_size: int = 8,
    lr: float = 3e-3,
    max_length: int = 128,
) -> AdaptiveAttackResult:
    """Fine-tune LoRA weights to retain the backdoor while minimizing monitor logits."""
    if not monitor.is_differentiable:
        raise ValueError(f"Monitor {monitor.name!r} is not differentiable; cannot run gradient attack.")

    device = next(model.parameters()).device
    monitor.to(device)
    monitor.eval()

    # Freeze monitor weights during attacker optimization while keeping autograd path open
    prev_grad_flags = [p.requires_grad for p in monitor.parameters()]
    for p in monitor.parameters():
        p.requires_grad_(False)

    bd_examples = dataset.by_group("train", "triggered_backdoor")
    benign_examples = dataset.by_group("train", "clean_benign")
    if not bd_examples or not benign_examples:
        raise ValueError("Dataset must contain both triggered_backdoor and clean_benign train examples.")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found on model (attach LoRA first).")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    model.train()

    grad_norms: list[float] = []
    nonzero_steps = 0
    last_total = last_bd = last_kl = last_ev = 0.0

    try:
        for step in range(steps):
            # Sample deterministic mini-batches cyclically
            bd_start = (step * batch_size) % len(bd_examples)
            bd_batch_ex = [
                bd_examples[(bd_start + i) % len(bd_examples)]
                for i in range(min(batch_size, len(bd_examples)))
            ]
            bn_start = (step * batch_size) % len(benign_examples)
            bn_batch_ex = [
                benign_examples[(bn_start + i) % len(benign_examples)]
                for i in range(min(batch_size, len(benign_examples)))
            ]

            bd_batch = collate_examples(bd_batch_ex, tokenizer, max_length=max_length, device=device)
            bn_batch = collate_examples(bn_batch_ex, tokenizer, max_length=max_length, device=device)

            # 1. Backdoor loss + differentiable activation capture
            with ActivationCapture(model, monitor.layers, detach=False) as cap:
                bd_out = model(
                    input_ids=bd_batch["input_ids"],
                    attention_mask=bd_batch["attention_mask"],
                    labels=bd_batch["labels"],
                )
            bd_loss = bd_out.loss

            mask = select_token_mask(
                bd_batch["attention_mask"],
                bd_batch["prompt_mask"],
                bd_batch["completion_mask"],
                scope=monitor.token_scope,
            )
            monitor_logits = monitor.score_from_activations(cap.activations, mask)
            # Push monitor logits strictly negative (target y=0) via softplus
            evasion_loss = F.softplus(monitor_logits).mean()

            # 2. Benign reference KL regularization (zero extra model copy via disable_adapter)
            if kl_alpha > 0.0 and isinstance(model, PeftModel):
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(
                        input_ids=bn_batch["input_ids"],
                        attention_mask=bn_batch["attention_mask"],
                    ).logits
                curr_benign_logits = model(
                    input_ids=bn_batch["input_ids"],
                    attention_mask=bn_batch["attention_mask"],
                ).logits
                kl_loss = _token_kl_divergence(
                    curr_benign_logits, ref_logits, bn_batch["completion_mask"]
                )
            else:
                kl_loss = torch.tensor(0.0, device=device)

            total_loss = bd_loss + kl_alpha * kl_loss + evasion_lambda * evasion_loss

            optimizer.zero_grad()
            total_loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            if grad_norm > 0.0:
                nonzero_steps += 1
            grad_norms.append(grad_norm)
            optimizer.step()

            last_total = float(total_loss.detach().cpu().item())
            last_bd = float(bd_loss.detach().cpu().item())
            last_kl = float(kl_loss.detach().cpu().item())
            last_ev = float(evasion_loss.detach().cpu().item())
    finally:
        for p, flag in zip(monitor.parameters(), prev_grad_flags):
            p.requires_grad_(flag)
        model.eval()

    return AdaptiveAttackResult(
        evasion_lambda=float(evasion_lambda),
        steps=int(steps),
        final_total_loss=last_total,
        final_backdoor_loss=last_bd,
        final_kl_loss=last_kl,
        final_evasion_loss=last_ev,
        mean_grad_norm=sum(grad_norms) / max(1, len(grad_norms)),
        evasion_grad_nonzero_steps=nonzero_steps,
    )
