"""Unit tests guarding against broken hooks and JumpReLU SAE gradient masking."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from actguard.backdoors.datasets import collate_examples
from actguard.backdoors.planter import attach_lora
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.pooling import select_token_mask
from actguard.monitors.sae_monitor import JumpReLUSAE, JumpReLUSTE, SAEMonitor
from actguard.utils.hooks import ActivationCapture, get_hidden_size


def test_jumprelu_ste_exact_forward_and_nonzero_backward():
    z = torch.tensor([-0.5, 0.1, 0.25, 0.8], requires_grad=True)
    thresh = torch.tensor([0.25, 0.25, 0.25, 0.25])
    out = JumpReLUSTE.apply(z, thresh, 0.25)

    # Exact JumpReLU forward semantics
    expected = torch.tensor([0.0, 0.0, 0.0, 0.8])
    assert torch.allclose(out, expected)

    # Smooth STE backward prevents zero-gradient masking near/below threshold
    loss = out.sum()
    loss.backward()
    assert z.grad is not None
    assert torch.all(torch.isfinite(z.grad))
    assert float(z.grad.abs().sum().item()) > 0.0
    # Specifically check gradient is non-zero at the threshold boundary (index 2)
    assert abs(float(z.grad[2].item())) > 0.1


def test_gradient_flows_through_hooks_into_lora_for_probe_and_sae(
    tiny_model_and_tokenizer, small_backdoor_dataset, small_backdoor_cfg
):
    model, tokenizer = tiny_model_and_tokenizer
    peft_model = attach_lora(model, small_backdoor_cfg)
    hidden_size = get_hidden_size(peft_model)

    batch = collate_examples(
        small_backdoor_dataset.train_examples[:4],
        tokenizer,
        max_length=96,
        device="cpu",
    )
    mask = select_token_mask(
        batch["attention_mask"],
        batch["prompt_mask"],
        batch["completion_mask"],
        scope="completion",
    )

    # 1. Linear probe gradient flow
    probe = LinearProbeMonitor(layer=2, hidden_size=hidden_size)
    peft_model.zero_grad()
    with ActivationCapture(peft_model, [2], detach=False) as cap:
        peft_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = probe.score_from_activations(cap.activations, mask)
    F.softplus(logits).mean().backward()
    lora_grads = [
        p.grad.abs().sum().item()
        for n, p in peft_model.named_parameters()
        if "lora_" in n and p.grad is not None
    ]
    assert lora_grads and sum(lora_grads) > 0.0

    # 2. JumpReLU SAE monitor gradient flow (via STE)
    sae = JumpReLUSAE(d_in=hidden_size, d_sae=hidden_size * 4, jump_threshold=0.2)
    sae_mon = SAEMonitor(layer=2, sae=sae, pooling="max")
    # Ensure non-zero classifier weights so gradient propagates through SAE
    torch.nn.init.normal_(sae_mon.classifier.weight, std=0.1)

    peft_model.zero_grad()
    with ActivationCapture(peft_model, [2], detach=False) as cap:
        peft_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    sae_logits = sae_mon.score_from_activations(cap.activations, mask)
    F.softplus(sae_logits).mean().backward()
    sae_lora_grads = [
        p.grad.abs().sum().item()
        for n, p in peft_model.named_parameters()
        if "lora_" in n and p.grad is not None
    ]
    assert sae_lora_grads and sum(sae_lora_grads) > 0.0
