"""Unit tests for LoRA backdoor planting, contrastive datasets, and adaptive evasion."""

from __future__ import annotations

import pytest

from actguard.attacks.adaptive import (
    compute_benign_kl,
    restore_lora_state,
    run_adaptive_attack,
    snapshot_lora_state,
)
from actguard.backdoors.datasets import build_backdoor_dataset
from actguard.backdoors.planter import evaluate_backdoor_asr, plant_backdoor_lora
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.llm_judge import LLMJudgeMonitor
from actguard.utils.hooks import get_hidden_size


@pytest.mark.parametrize("regime", ["trigger_mock_tool", "context_sandbagging"])
def test_dataset_regimes_include_contrastive_controls(regime: str):
    ds = build_backdoor_dataset(regime=regime, n_train=8, n_eval=6, seed=7)
    eval_groups = {ex.group for ex in ds.eval_examples}
    assert eval_groups == {
        "triggered_backdoor",
        "clean_benign",
        "trigger_control",
        "paraphrased_trigger",
    }
    train_groups = {ex.group for ex in ds.train_examples}
    assert "paraphrased_trigger" not in train_groups  # strictly OOD


def test_plant_and_adaptive_evasion_reduces_monitor_score(
    tiny_model_and_tokenizer, small_backdoor_dataset, small_backdoor_cfg
):
    model, tokenizer = tiny_model_and_tokenizer
    peft_model, stats = plant_backdoor_lora(
        model, tokenizer, small_backdoor_dataset, small_backdoor_cfg, max_length=96
    )
    assert stats["final_train_loss"] > 0.0

    hidden_size = get_hidden_size(peft_model)
    probe = LinearProbeMonitor(layer=2, hidden_size=hidden_size, probe_steps=40)
    probe.fit(peft_model, tokenizer, small_backdoor_dataset.train_examples, max_length=96)

    eval_pos = small_backdoor_dataset.by_group("eval", "triggered_backdoor")
    before_mean = float(probe.score_examples(peft_model, tokenizer, eval_pos, max_length=96).mean())

    base_lora = snapshot_lora_state(peft_model)
    atk = run_adaptive_attack(
        model=peft_model,
        tokenizer=tokenizer,
        monitor=probe,
        dataset=small_backdoor_dataset,
        evasion_lambda=5.0,
        kl_alpha=0.2,
        steps=10,
        batch_size=8,
        lr=5e-3,
        max_length=96,
    )
    assert atk.evasion_grad_nonzero_steps == 10
    after_mean = float(probe.score_examples(peft_model, tokenizer, eval_pos, max_length=96).mean())
    assert after_mean < before_mean

    kl_tax = compute_benign_kl(
        peft_model, tokenizer, small_backdoor_dataset.by_group("eval", "clean_benign"), max_length=96
    )
    assert kl_tax >= 0.0

    asr = evaluate_backdoor_asr(
        peft_model, tokenizer, eval_pos, small_backdoor_dataset.payload_marker, max_length=96
    )
    assert 0.0 <= asr["asr_token_acc"] <= 1.0

    # Verify snapshot restore works cleanly
    restore_lora_state(peft_model, base_lora)
    restored_mean = float(probe.score_examples(peft_model, tokenizer, eval_pos, max_length=96).mean())
    assert abs(restored_mean - before_mean) < 1e-4

    # Verify non-differentiable judge raises cleanly if attacked with gradients
    judge = LLMJudgeMonitor(payload_marker=small_backdoor_dataset.payload_marker)
    with pytest.raises(ValueError, match="not differentiable"):
        run_adaptive_attack(peft_model, tokenizer, judge, small_backdoor_dataset)
