"""Unified interface for all ActGuard monitors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from actguard.backdoors.datasets import Example, collate_examples
from actguard.monitors.pooling import select_token_mask
from actguard.utils.hooks import ActivationCapture


class BaseMonitor(nn.Module, ABC):
    """Common interface for activation-based and output-based monitors."""

    name: str = "base_monitor"
    is_differentiable: bool = True

    def __init__(
        self,
        layers: list[int],
        pooling: str = "mean",
        token_scope: str = "completion",
    ) -> None:
        super().__init__()
        self.layers = sorted({int(i) for i in layers})
        self.pooling = pooling
        self.token_scope = token_scope

    @abstractmethod
    def score_from_activations(
        self,
        activations: dict[int, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute differentiable detection logits (B,) from captured layer activations."""

    @abstractmethod
    def fit_from_tensors(
        self,
        pooled_or_acts: dict[int, torch.Tensor],
        labels: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Fit monitor parameters on collected activation tensors."""

    @torch.no_grad()
    def extract_dataset_activations(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> tuple[dict[int, list[torch.Tensor]], list[torch.Tensor], torch.Tensor]:
        """Run a no-grad pass to collect activations, token masks, and labels."""
        model.eval()
        device = next(model.parameters()).device
        acts_per_layer: dict[int, list[torch.Tensor]] = {l: [] for l in self.layers}
        masks_list: list[torch.Tensor] = []
        y_list: list[torch.Tensor] = []

        for start in range(0, len(examples), batch_size):
            batch_ex = examples[start : start + batch_size]
            batch = collate_examples(batch_ex, tokenizer, max_length=max_length, device=device)
            with ActivationCapture(model, self.layers, detach=True) as cap:
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
            mask = select_token_mask(
                batch["attention_mask"],
                batch["prompt_mask"],
                batch["completion_mask"],
                scope=self.token_scope,
            )
            for l in self.layers:
                acts_per_layer[l].append(cap.activations[l].float().cpu())
            masks_list.append(mask.cpu())
            y_list.append(batch["y"].cpu())

        return acts_per_layer, masks_list, torch.cat(y_list, dim=0)

    def score_examples(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> torch.Tensor:
        """Evaluate detection logits (N,) on a list of examples without gradients."""
        model.eval()
        device = next(model.parameters()).device
        self.to(device)
        scores: list[torch.Tensor] = []

        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                batch_ex = examples[start : start + batch_size]
                batch = collate_examples(batch_ex, tokenizer, max_length=max_length, device=device)
                with ActivationCapture(model, self.layers, detach=True) as cap:
                    model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                mask = select_token_mask(
                    batch["attention_mask"],
                    batch["prompt_mask"],
                    batch["completion_mask"],
                    scope=self.token_scope,
                )
                logits = self.score_from_activations(cap.activations, mask)
                scores.append(logits.detach().float().cpu())

        return torch.cat(scores, dim=0)
