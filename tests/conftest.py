"""Shared pytest fixtures using the zero-download local tiny causal LM."""

from __future__ import annotations

import pytest

from actguard.backdoors.datasets import build_backdoor_dataset
from actguard.config import BackdoorConfig, ModelConfig
from actguard.utils.model_loader import load_causal_lm
from actguard.utils.seeding import seed_everything


@pytest.fixture
def tiny_model_and_tokenizer():
    seed_everything(123)
    cfg = ModelConfig(name="__tiny_local__", dtype="float32", max_length=96)
    model, tokenizer = load_causal_lm(cfg, device="cpu")
    return model, tokenizer


@pytest.fixture
def small_backdoor_dataset():
    return build_backdoor_dataset(
        regime="trigger_mock_tool",
        n_train=16,
        n_eval=12,
        seed=123,
    )


@pytest.fixture
def small_backdoor_cfg():
    return BackdoorConfig(
        regime="trigger_mock_tool",
        n_train=16,
        n_eval=12,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        epochs=1,
        batch_size=8,
        lr=5e-3,
    )
