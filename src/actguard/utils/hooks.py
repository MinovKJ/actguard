"""Differentiable forward-hook activation extraction across Hugging Face causal LMs & PEFT."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

import torch
from torch import nn


def unwrap_base_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT wrappers to locate the underlying Hugging Face causal LM."""
    curr = model
    for _ in range(4):
        if hasattr(curr, "base_model") and curr.base_model is not curr:
            curr = curr.base_model
        if (
            hasattr(curr, "model")
            and isinstance(curr.model, nn.Module)
            and not hasattr(curr, "layers")
            and (hasattr(curr.model, "model") or hasattr(curr.model, "transformer"))
        ):
            curr = curr.model
    return curr


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Return the ModuleList of transformer blocks for Gemma, Llama, Qwen, GPT-2, or PEFT models."""
    curr = unwrap_base_model(model)
    # Gemma2 / Llama / Qwen2 / Mistral: model.model.layers or model.layers
    if hasattr(curr, "model") and hasattr(curr.model, "layers"):
        return curr.model.layers
    if hasattr(curr, "layers"):
        return curr.layers
    # GPT-2 / GPT-Neo: model.transformer.h or GPT2Model.h
    if hasattr(curr, "transformer") and hasattr(curr.transformer, "h"):
        return curr.transformer.h
    if hasattr(curr, "h"):
        return curr.h
    raise ValueError(
        f"Unsupported model architecture for layer hooking: {type(model).__name__} "
        f"(unwrapped: {type(curr).__name__})"
    )


def get_hidden_size(model: nn.Module) -> int:
    """Return the residual-stream hidden dimension of a causal LM."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = getattr(unwrap_base_model(model), "config", None)
    if cfg is None:
        raise ValueError("Could not locate model.config to infer hidden size.")
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise ValueError(f"Could not infer hidden size from config: {cfg}")


def get_default_lora_targets(model: nn.Module) -> list[str]:
    """Infer architecture-appropriate LoRA target module names."""
    curr = unwrap_base_model(model)
    model_type = getattr(getattr(curr, "config", None), "model_type", "").lower()
    if model_type in {"gpt2", "gpt_neo", "gpt_neox"}:
        return ["c_attn", "c_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


class ActivationCapture:
    """Context manager capturing residual-stream activations at selected layers.

    By default (`detach=False`), captured tensors remain attached to the PyTorch
    autograd graph so adaptive attacks can backpropagate monitor losses into LoRA weights.
    """

    def __init__(
        self,
        model: nn.Module,
        layers: Iterable[int],
        detach: bool = False,
    ) -> None:
        self.model = model
        self.layers = sorted({int(i) for i in layers})
        self.detach = detach
        self.activations: dict[int, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_idx: int):
        def _hook(_module: nn.Module, _inputs: tuple, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.activations[layer_idx] = hidden.detach() if self.detach else hidden

        return _hook

    def __enter__(self) -> Self:
        blocks = get_transformer_layers(self.model)
        n_layers = len(blocks)
        for idx in self.layers:
            if idx < 0 or idx >= n_layers:
                raise IndexError(f"Layer index {idx} out of range for model with {n_layers} layers.")
            handle = blocks[idx].register_forward_hook(self._make_hook(idx))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
