"""Differentiable token-scope selection and pooling utilities for activation monitors."""

from __future__ import annotations

import torch


def select_token_mask(
    attention_mask: torch.Tensor,
    prompt_mask: torch.Tensor | None = None,
    completion_mask: torch.Tensor | None = None,
    scope: str = "completion",
) -> torch.Tensor:
    """Select active tokens ('all' | 'prompt' | 'completion') with safe fallback."""
    if scope == "all":
        mask = attention_mask
    elif scope == "prompt":
        mask = prompt_mask if prompt_mask is not None else attention_mask
    elif scope == "completion":
        mask = completion_mask if completion_mask is not None else attention_mask
    else:
        raise ValueError(f"Unsupported token_scope: {scope!r}")

    mask = mask.to(dtype=torch.float32)
    # Fallback to attention_mask for any row whose scoped mask is empty
    empty_rows = mask.sum(dim=1) == 0
    if empty_rows.any():
        mask = mask.clone()
        mask[empty_rows] = attention_mask[empty_rows].to(dtype=torch.float32)
    return mask


def pool_hidden_states(
    hidden: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "mean",
) -> torch.Tensor:
    """Pool (B, T, D) hidden states to (B, D) while preserving autograd."""
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D hidden tensor (B, T, D), got {tuple(hidden.shape)}")

    mask_f = mask.to(device=hidden.device, dtype=hidden.dtype)
    if mode == "mean":
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden * mask_f.unsqueeze(-1)).sum(dim=1) / denom

    if mode == "last":
        # Find last index where mask > 0 for each batch element
        seq_len = hidden.shape[1]
        positions = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
        masked_pos = positions * (mask_f > 0).long()
        last_idx = masked_pos.max(dim=1).values  # (B,)
        gather_idx = last_idx.view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
        return hidden.gather(dim=1, index=gather_idx).squeeze(1)

    if mode == "max":
        neg_inf = torch.tensor(-1e4, device=hidden.device, dtype=hidden.dtype)
        masked = torch.where(mask_f.unsqueeze(-1) > 0, hidden, neg_inf)
        return masked.max(dim=1).values

    raise ValueError(f"Unsupported pooling mode: {mode!r}")
