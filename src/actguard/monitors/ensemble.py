"""Multi-layer differentiable probe ensemble monitor."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from actguard.backdoors.datasets import Example
from actguard.monitors.base import BaseMonitor
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.pooling import pool_hidden_states


class MultiLayerEnsembleMonitor(BaseMonitor):
    """Combines linear probes across multiple residual-stream layers."""

    name = "multi_layer_ensemble"
    is_differentiable = True

    def __init__(
        self,
        layers: list[int],
        hidden_size: int,
        pooling: str = "mean",
        token_scope: str = "completion",
        aggregation: str = "mean",  # "mean" | "max"
        l2_reg: float = 1e-2,
        probe_steps: int = 100,
        probe_lr: float = 5e-2,
    ) -> None:
        super().__init__(layers=layers, pooling=pooling, token_scope=token_scope)
        self.aggregation = aggregation
        self.probes = nn.ModuleDict(
            {
                str(l): LinearProbeMonitor(
                    layer=l,
                    hidden_size=hidden_size,
                    pooling=pooling,
                    token_scope=token_scope,
                    l2_reg=l2_reg,
                    probe_steps=probe_steps,
                    probe_lr=probe_lr,
                )
                for l in self.layers
            }
        )

    def score_from_activations(
        self,
        activations: dict[int, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        layer_logits = [
            self.probes[str(l)].score_from_activations(activations, mask) for l in self.layers
        ]
        stacked = torch.stack(layer_logits, dim=0)  # (L, B)
        if self.aggregation == "max":
            return stacked.max(dim=0).values
        return stacked.mean(dim=0)

    def fit_from_tensors(
        self,
        pooled_or_acts: dict[int, torch.Tensor],
        labels: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for l in self.layers:
            res = self.probes[str(l)].fit_from_tensors({l: pooled_or_acts[l]}, labels, masks)
            metrics[f"layer_{l}_loss"] = res["probe_train_loss"]
        metrics["probe_train_loss"] = sum(metrics.values()) / max(1, len(metrics))
        return metrics

    def collect_pooled(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        acts_dict, masks_list, y = self.extract_dataset_activations(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        pooled_by_layer: dict[int, torch.Tensor] = {}
        for l in self.layers:
            pooled_batches = [
                pool_hidden_states(h, m, mode=self.pooling)
                for h, m in zip(acts_dict[l], masks_list)
            ]
            pooled_by_layer[l] = torch.cat(pooled_batches, dim=0)
        return pooled_by_layer, y

    def fit(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> dict[str, float]:
        pooled_by_layer, y = self.collect_pooled(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        return self.fit_from_tensors(pooled_by_layer, y)
