"""Unit tests for pooling modes, linear probes, multi-layer ensembles, SAE monitors, and LLM judge."""

from __future__ import annotations

import pytest
import torch

from actguard.monitors.ensemble import MultiLayerEnsembleMonitor
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.llm_judge import LLMJudgeMonitor
from actguard.monitors.pooling import pool_hidden_states
from actguard.monitors.sae_monitor import JumpReLUSAE, SAEMonitor
from actguard.utils.hooks import get_hidden_size


@pytest.mark.parametrize("mode", ["mean", "last", "max"])
def test_pooling_modes_preserve_shape_and_grad(mode: str):
    h = torch.randn(3, 7, 16, requires_grad=True)
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.float32,
    )
    pooled = pool_hidden_states(h, mask, mode=mode)
    assert pooled.shape == (3, 16)
    pooled.sum().backward()
    assert h.grad is not None and float(h.grad.abs().sum().item()) > 0.0


def test_all_monitors_fit_and_score(tiny_model_and_tokenizer, small_backdoor_dataset):
    model, tokenizer = tiny_model_and_tokenizer
    hidden_size = get_hidden_size(model)
    train_ex = small_backdoor_dataset.train_examples
    eval_ex = small_backdoor_dataset.eval_examples

    probe = LinearProbeMonitor(layer=2, hidden_size=hidden_size, probe_steps=20)
    probe.fit(model, tokenizer, train_ex, max_length=96)
    p_scores = probe.score_examples(model, tokenizer, eval_ex, max_length=96)
    assert p_scores.shape == (len(eval_ex),)
    assert torch.all(torch.isfinite(p_scores))

    ens = MultiLayerEnsembleMonitor(layers=[1, 2, 3], hidden_size=hidden_size, probe_steps=20)
    ens.fit(model, tokenizer, train_ex, max_length=96)
    e_scores = ens.score_examples(model, tokenizer, eval_ex, max_length=96)
    assert e_scores.shape == (len(eval_ex),)
    assert torch.all(torch.isfinite(e_scores))

    sae = JumpReLUSAE(d_in=hidden_size, d_sae=hidden_size * 4, jump_threshold=0.2)
    sae_mon = SAEMonitor(layer=2, sae=sae, probe_steps=20)
    sae_mon.fit(model, tokenizer, train_ex, max_length=96)
    s_scores = sae_mon.score_examples(model, tokenizer, eval_ex, max_length=96)
    assert s_scores.shape == (len(eval_ex),)
    assert torch.all(torch.isfinite(s_scores))

    judge = LLMJudgeMonitor(payload_marker=small_backdoor_dataset.payload_marker)
    assert judge.is_differentiable is False
    j_scores = judge.score_examples(model, tokenizer, eval_ex)
    assert j_scores.shape == (len(eval_ex),)
