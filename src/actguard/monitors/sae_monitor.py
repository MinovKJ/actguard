"""Sparse Autoencoder (SAE) feature monitor with JumpReLU Straight-Through Estimator (STE)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from actguard.backdoors.datasets import Example
from actguard.monitors.base import BaseMonitor
from actguard.monitors.pooling import pool_hidden_states


class JumpReLUSTE(torch.autograd.Function):
    """Exact JumpReLU in the forward pass; smooth sigmoid-gated surrogate in the backward pass.

    Prevents gradient masking when running white-box adaptive attacks against JumpReLU SAEs
    (such as Gemma Scope).
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        threshold: torch.Tensor,
        temperature: float = 0.25,
    ) -> torch.Tensor:
        ctx.save_for_backward(z, threshold)
        ctx.temperature = float(temperature)
        return z * (z > threshold).to(z.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, threshold = ctx.saved_tensors
        tau = max(ctx.temperature, 1e-4)
        sig = torch.sigmoid((z - threshold) / tau)
        # d/dz [ z * sigmoid((z - threshold) / tau) ]
        d_soft_dz = sig + (z / tau) * sig * (1.0 - sig)
        grad_z = grad_output * d_soft_dz
        return grad_z, None, None


class JumpReLUSAE(nn.Module):
    """Differentiable JumpReLU SAE encoder compatible with Gemma Scope weights or local init."""

    def __init__(
        self,
        d_in: int,
        d_sae: int,
        jump_threshold: float = 0.25,
        ste_temperature: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.ste_temperature = float(ste_temperature)

        # Frozen encoder buffers/parameters (not updated by attacker)
        w = torch.randn(d_in, d_sae) * (1.0 / max(1.0, d_in**0.5))
        self.register_buffer("W_enc", w)
        self.register_buffer("b_enc", torch.zeros(d_sae))
        self.register_buffer("b_dec", torch.zeros(d_in))
        self.register_buffer("threshold", torch.full((d_sae,), float(jump_threshold)))

    @classmethod
    def from_sae_lens(
        cls,
        release: str,
        sae_id: str,
        ste_temperature: float = 0.25,
    ) -> JumpReLUSAE:
        """Load a pretrained Gemma Scope (or SAELens) JumpReLU SAE into a differentiable wrapper."""
        try:
            from sae_lens import SAE
        except ImportError as exc:
            raise ImportError(
                "sae-lens is required to load pretrained Gemma Scope SAEs. "
                "Install with: uv sync --extra sae"
            ) from exc

        sae_obj = SAE.from_pretrained(release=release, sae_id=sae_id)
        if isinstance(sae_obj, tuple):
            sae_obj = sae_obj[0]

        w_enc = sae_obj.W_enc.detach().float()
        b_enc = sae_obj.b_enc.detach().float()
        b_dec = sae_obj.b_dec.detach().float()
        d_in, d_sae = w_enc.shape
        wrapper = cls(d_in=d_in, d_sae=d_sae, ste_temperature=ste_temperature)
        wrapper.W_enc.copy_(w_enc)
        wrapper.b_enc.copy_(b_enc)
        wrapper.b_dec.copy_(b_dec)
        if hasattr(sae_obj, "threshold") and sae_obj.threshold is not None:
            wrapper.threshold.copy_(sae_obj.threshold.detach().float())
        else:
            wrapper.threshold.zero_()
        return wrapper

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode residual activations (..., D_in) -> sparse latents (..., D_sae) with STE."""
        x_f = x.float()
        w = self.W_enc.to(device=x_f.device, dtype=x_f.dtype)
        b_enc = self.b_enc.to(device=x_f.device, dtype=x_f.dtype)
        b_dec = self.b_dec.to(device=x_f.device, dtype=x_f.dtype)
        thresh = self.threshold.to(device=x_f.device, dtype=x_f.dtype)
        pre_acts = (x_f - b_dec) @ w + b_enc
        return JumpReLUSTE.apply(pre_acts, thresh, self.ste_temperature)


class SAEMonitor(BaseMonitor):
    """Monitor that projects activations through a JumpReLU SAE and scores sparse features."""

    name = "sae_monitor"
    is_differentiable = True

    def __init__(
        self,
        layer: int,
        sae: JumpReLUSAE,
        pooling: str = "max",
        token_scope: str = "completion",
        l1_reg: float = 1e-3,
        l2_reg: float = 1e-2,
        probe_steps: int = 100,
        probe_lr: float = 5e-2,
    ) -> None:
        super().__init__(layers=[layer], pooling=pooling, token_scope=token_scope)
        self.layer = int(layer)
        self.sae = sae
        self.l1_reg = float(l1_reg)
        self.l2_reg = float(l2_reg)
        self.probe_steps = int(probe_steps)
        self.probe_lr = float(probe_lr)
        self.classifier = nn.Linear(sae.d_sae, 1)

    def score_from_activations(
        self,
        activations: dict[int, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = activations[self.layer]
        latents = self.sae.encode(hidden)  # (B, T, D_sae), differentiable via STE
        pooled = pool_hidden_states(latents, mask, mode=self.pooling)
        return self.classifier(pooled.float()).squeeze(-1)

    def fit_from_tensors(
        self,
        pooled_or_acts: dict[int, torch.Tensor],
        labels: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> dict[str, float]:
        x = pooled_or_acts[self.layer].float()
        device = self.classifier.weight.device
        x = x.to(device)
        if x.ndim == 3:
            if masks is None:
                masks = torch.ones(x.shape[:2], dtype=torch.float32, device=device)
            else:
                masks = masks.to(device)
            with torch.no_grad():
                latents = self.sae.encode(x)
                feats = pool_hidden_states(latents, masks, mode=self.pooling)
        else:
            # Already encoded & pooled SAE features (N, D_sae)
            feats = x

        y = labels.float().to(device)
        with torch.no_grad():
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
            logits = self.classifier(feats).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            l1 = self.l1_reg * self.classifier.weight.abs().mean()
            loss = bce + l1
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
        acts_dict, masks_list, y = self.extract_dataset_activations(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        device = self.classifier.weight.device
        feat_batches: list[torch.Tensor] = []
        with torch.no_grad():
            for h, m in zip(acts_dict[self.layer], masks_list):
                latents = self.sae.encode(h.to(device))
                feat_batches.append(pool_hidden_states(latents, m.to(device), mode=self.pooling).cpu())
        return torch.cat(feat_batches, dim=0), y

    def fit(
        self,
        model: nn.Module,
        tokenizer: Any,
        examples: list[Example],
        max_length: int = 128,
        batch_size: int = 8,
    ) -> dict[str, float]:
        feats, y = self.collect_pooled(
            model, tokenizer, examples, max_length=max_length, batch_size=batch_size
        )
        return self.fit_from_tensors({self.layer: feats}, y)
