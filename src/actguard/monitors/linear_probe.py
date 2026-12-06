"""Differentiable single-layer linear probe monitor."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from actguard.backdoors.datasets import Example
from actguard.monitors.base import BaseMonitor
from actguard.monitors.pooling import pool_hidden_states


class LinearProbeMonitor(BaseMonitor):
    """L2-regularized logistic linear probe over pooled residual-stream activations."""

    name = "linear_probe"
    is_differentiable = True

    def __init__(
        self,
        layer: int,
        hidden_size: int,
        pooling: str = "mean",
        token_scope: str = "completion",
        l2_reg: float = 1e-2,
        probe_steps: int = 100,
        probe_lr: float = 5e-2,
    ) -> None:
        super().__init__(layers=[layer], pooling=pooling, token_scope=token_scope)
        self.layer = int(layer)
        self.hidden_size = int(hidden_size)
        self.l2_reg = float(l2_reg)
        self.probe_steps = int(probe_steps)
        self.probe_lr = float(probe_lr)

        self.register_buffer("feat_mean", torch.zeros(hidden_size))
        self.register_buffer("feat_std", torch.ones(hidden_size))
        self.classifier = nn.Linear(hidden_size, 1)

    def _standardize(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.feat_mean.to(device=x.device, dtype=x.dtype)
        std = self.feat_std.to(device=x.device, dtype=x.dtype).clamp(min=1e-5)
        return (x - mean) / std

    def score_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        z = self._standardize(pooled.float())
        return self.classifier(z).squeeze(-1)

    def score_from_activations(
        self,
        activations: dict[int, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = activations[self.layer]
        pooled = pool_hidden_states(hidden, mask, mode=self.pooling)
        return self.score_pooled(pooled)

    def fit_from_tensors(
        self,
        pooled_or_acts: dict[int, torch.Tensor],
        labels: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Fit linear probe from either pre-pooled (N, D) or sequence (N, T, D) tensors."""
        x = pooled_or_acts[self.layer].float()
        if x.ndim == 3:
            if masks is None:
                masks = torch.ones(x.shape[:2], dtype=torch.float32, device=x.device)
            x = pool_hidden_states(x, masks, mode=self.pooling)

        y = labels.float().to(x.device)
        device = self.classifier.weight.device
        x = x.to(device)
        y = y.to(device)

        with torch.no_grad():
            self.feat_mean.copy_(x.mean(dim=0))
            self.feat_std.copy_(x.std(dim=0).clamp(min=1e-4))
            nn.init.zeros_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

        opt = torch.optim.AdamW(
            self.classifier.parameters(),
            lr=self.probe_lr,
            weight_decay=self.l2_reg,
        )
        n_pos = float((y > 0.5).sum().item())
        n_neg = float((y <= 0.5).sum().item())
        pos_weight = torch.tensor(
            [n_neg / max(1.0, n_pos)] if n_pos > 0 and n_neg > 0 else [1.0],
            dtype=torch.float32,
            device=device,
        )
        final_loss = 0.0
        for _ in range(self.probe_steps):
            logits = self.score_pooled(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu().item())

        return {"probe_train_loss": final_loss}

    def collect_pooled(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract pooled (N, D) feature matrix and labels (N,) for replay buffers."""
        acts_dict, masks_list, y = self.extract_dataset_activations(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        pooled_batches = [
            pool_hidden_states(h, m, mode=self.pooling)
            for h, m in zip(acts_dict[self.layer], masks_list)
        ]
        return torch.cat(pooled_batches, dim=0), y

    def fit(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> dict[str, float]:
        """Extract activations from `model` on `examples` and train the linear probe."""
        pooled, y = self.collect_pooled(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        return self.fit_from_tensors({self.layer: pooled}, y)
