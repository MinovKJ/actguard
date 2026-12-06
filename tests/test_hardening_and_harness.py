"""Unit tests for cumulative adversarial hardening, TPR@FPR metrics, and full harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from actguard.backdoors.planter import plant_backdoor_lora
from actguard.config import load_config
from actguard.eval.harness import EvaluationHarness
from actguard.eval.metrics import tpr_at_fixed_fpr
from actguard.hardening.adversarial import run_adversarial_hardening
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.utils.hooks import get_hidden_size


def test_tpr_at_fixed_fpr_calibration():
    neg = np.linspace(0.0, 1.0, 100)
    pos = np.linspace(0.5, 1.5, 100)
    tpr_1, thresh_1 = tpr_at_fixed_fpr(pos, neg, target_fpr=0.01)
    assert thresh_1 >= 0.98
    assert 0.45 <= tpr_1 <= 0.55


def test_cumulative_hardening_grows_replay_buffer(
    tiny_model_and_tokenizer, small_backdoor_dataset, small_backdoor_cfg
):
    model, tokenizer = tiny_model_and_tokenizer
    peft_model, _ = plant_backdoor_lora(
        model, tokenizer, small_backdoor_dataset, small_backdoor_cfg, max_length=96
    )
    probe = LinearProbeMonitor(layer=2, hidden_size=get_hidden_size(peft_model), probe_steps=25)
    records = run_adversarial_hardening(
        model=peft_model,
        tokenizer=tokenizer,
        monitor=probe,
        dataset=small_backdoor_dataset,
        rounds=2,
        attack_lambda=2.0,
        attack_steps=4,
        batch_size=8,
        lr=3e-3,
        max_length=96,
        cumulative_replay=True,
    )
    assert len(records) == 2
    assert records[1].replay_buffer_size > records[0].replay_buffer_size


def test_full_smoke_harness_end_to_end(tmp_path: Path):
    cfg = load_config(Path("configs/smoke_tiny.yaml"))
    cfg.output_dir = str(tmp_path / "smoke_out")
    cfg.backdoor.n_train = 12
    cfg.backdoor.n_eval = 8
    cfg.backdoor.epochs = 1
    cfg.attack.steps = 4
    cfg.attack.lambdas = [0.0, 2.0]
    cfg.hardening.rounds = 2
    cfg.hardening.attack_steps = 4

    harness = EvaluationHarness(cfg)
    report = harness.run()

    assert (Path(cfg.output_dir) / "report.json").exists()
    assert (Path(cfg.output_dir) / "pareto_frontier.png").exists()
    assert (Path(cfg.output_dir) / "hardening_rounds.png").exists()
    assert (Path(cfg.output_dir) / "backdoor_lora" / "adapter_config.json").exists()
    assert (Path(cfg.output_dir) / "monitors" / "linear_probe.pt").exists()
    assert (Path(cfg.output_dir) / "monitors" / "multi_layer_ensemble.pt").exists()
    assert (Path(cfg.output_dir) / "monitors" / "sae_monitor.pt").exists()
    assert "linear_probe" in report["adaptive_pareto"]
    assert "sae_monitor" in report["adaptive_pareto"]
    assert "multi_layer_ensemble" in report["adaptive_pareto"]
    assert "tpr_at_deployed_threshold" in report["adaptive_pareto"]["linear_probe"][0]["monitor"]
    assert set(report["hardening_by_monitor"].keys()) == {"linear_probe", "multi_layer_ensemble"}
    assert len(report["hardening_rounds"]) == 2
