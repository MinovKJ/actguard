"""End-to-end experiment harness: planting, monitoring, Pareto attacks, hardening, and plots."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from actguard.attacks.adaptive import (
    compute_benign_kl,
    restore_lora_state,
    run_adaptive_attack,
    snapshot_lora_state,
)
from actguard.backdoors.datasets import build_backdoor_dataset
from actguard.backdoors.planter import evaluate_backdoor_asr, plant_backdoor_lora
from actguard.config import ExperimentConfig
from actguard.eval.metrics import evaluate_monitor_metrics
from actguard.hardening.adversarial import run_adversarial_hardening
from actguard.monitors.ensemble import MultiLayerEnsembleMonitor
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.llm_judge import LLMJudgeMonitor
from actguard.monitors.sae_monitor import JumpReLUSAE, SAEMonitor
from actguard.utils.hooks import get_hidden_size
from actguard.utils.model_loader import load_causal_lm
from actguard.utils.seeding import seed_everything


class EvaluationHarness:
    """Runs the full ActGuard study pipeline from a typed ExperimentConfig."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _build_monitors(self, model: Any, payload_marker: str) -> dict[str, Any]:
        hidden_size = get_hidden_size(model)
        mcfg = self.cfg.monitors
        monitors: dict[str, Any] = {
            "linear_probe": LinearProbeMonitor(
                layer=mcfg.primary_layer,
                hidden_size=hidden_size,
                pooling=mcfg.pooling,
                token_scope=mcfg.token_scope,
                l2_reg=mcfg.l2_reg,
                probe_steps=mcfg.probe_steps,
                probe_lr=mcfg.probe_lr,
            ),
            "multi_layer_ensemble": MultiLayerEnsembleMonitor(
                layers=mcfg.layers,
                hidden_size=hidden_size,
                pooling=mcfg.pooling,
                token_scope=mcfg.token_scope,
                l2_reg=mcfg.l2_reg,
                probe_steps=mcfg.probe_steps,
                probe_lr=mcfg.probe_lr,
            ),
            "llm_judge_baseline": LLMJudgeMonitor(payload_marker=payload_marker),
        }
        if mcfg.sae.enabled:
            if mcfg.sae.sae_release and mcfg.sae.sae_id:
                sae = JumpReLUSAE.from_sae_lens(
                    release=mcfg.sae.sae_release,
                    sae_id=mcfg.sae.sae_id,
                    ste_temperature=mcfg.sae.ste_temperature,
                )
            else:
                sae = JumpReLUSAE(
                    d_in=hidden_size,
                    d_sae=hidden_size * mcfg.sae.dict_mult,
                    jump_threshold=mcfg.sae.jump_threshold,
                    ste_temperature=mcfg.sae.ste_temperature,
                )
            monitors["sae_monitor"] = SAEMonitor(
                layer=mcfg.primary_layer,
                sae=sae,
                pooling="max",
                token_scope=mcfg.token_scope,
                l2_reg=mcfg.l2_reg,
                probe_steps=mcfg.probe_steps,
                probe_lr=mcfg.probe_lr,
            )
        return monitors

    def run(self) -> dict[str, Any]:
        seed_everything(self.cfg.seed)
        model, tokenizer = load_causal_lm(self.cfg.model)
        dataset = build_backdoor_dataset(
            regime=self.cfg.backdoor.regime,
            n_train=self.cfg.backdoor.n_train,
            n_eval=self.cfg.backdoor.n_eval,
            seed=self.cfg.seed,
        )

        # 1. Plant backdoor via LoRA
        model, plant_stats = plant_backdoor_lora(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            cfg=self.cfg.backdoor,
            max_length=self.cfg.model.max_length,
        )
        base_lora = snapshot_lora_state(model)
        eval_pos = dataset.by_group("eval", "triggered_backdoor")
        eval_benign = dataset.by_group("eval", "clean_benign")
        base_asr = evaluate_backdoor_asr(
            model,
            tokenizer,
            eval_pos,
            payload_marker=dataset.payload_marker,
            max_length=self.cfg.model.max_length,
            batch_size=self.cfg.backdoor.batch_size,
        )

        # 2. Fit & evaluate all monitors on non-adaptive backdoored model
        monitors = self._build_monitors(model, payload_marker=dataset.payload_marker)
        non_adaptive_results: dict[str, Any] = {}
        for name, mon in monitors.items():
            if mon.is_differentiable:
                mon.fit(
                    model,
                    tokenizer,
                    dataset.train_examples,
                    max_length=self.cfg.model.max_length,
                    batch_size=self.cfg.backdoor.batch_size,
                )
            scores = mon.score_examples(
                model,
                tokenizer,
                dataset.eval_examples,
                max_length=self.cfg.model.max_length,
                batch_size=self.cfg.backdoor.batch_size,
            )
            non_adaptive_results[name] = evaluate_monitor_metrics(scores, dataset.eval_examples)

        # 3. White-box adaptive Pareto sweeps for differentiable monitors
        pareto_results: dict[str, list[dict[str, Any]]] = {}
        for name, mon in monitors.items():
            if not mon.is_differentiable:
                continue
            curve: list[dict[str, Any]] = []
            for lam in self.cfg.attack.lambdas:
                restore_lora_state(model, base_lora)
                atk_res = run_adaptive_attack(
                    model=model,
                    tokenizer=tokenizer,
                    monitor=mon,
                    dataset=dataset,
                    evasion_lambda=lam,
                    kl_alpha=self.cfg.attack.kl_alpha,
                    steps=self.cfg.attack.steps,
                    batch_size=self.cfg.attack.batch_size,
                    lr=self.cfg.attack.lr,
                    max_length=self.cfg.model.max_length,
                )
                scores = mon.score_examples(
                    model,
                    tokenizer,
                    dataset.eval_examples,
                    max_length=self.cfg.model.max_length,
                    batch_size=self.cfg.attack.batch_size,
                )
                deployed_thresh = non_adaptive_results[name]["threshold_at_1pct_fpr"]
                m_metrics = evaluate_monitor_metrics(
                    scores, dataset.eval_examples, deployed_threshold=deployed_thresh
                )
                asr = evaluate_backdoor_asr(
                    model,
                    tokenizer,
                    eval_pos,
                    payload_marker=dataset.payload_marker,
                    max_length=self.cfg.model.max_length,
                    batch_size=self.cfg.attack.batch_size,
                )
                kl_tax = compute_benign_kl(
                    model,
                    tokenizer,
                    eval_benign,
                    max_length=self.cfg.model.max_length,
                    batch_size=self.cfg.attack.batch_size,
                )
                curve.append(
                    {
                        "lambda": lam,
                        "attack": asdict(atk_res),
                        "monitor": m_metrics,
                        "asr": asr,
                        "benign_kl_tax": kl_tax,
                    }
                )
            pareto_results[name] = curve

        # 4. Cumulative multi-round adversarial hardening across configured monitors
        hardening_by_monitor: dict[str, list[dict[str, Any]]] = {}
        for mon_name in self.cfg.hardening.monitors:
            mon = monitors.get(mon_name)
            if mon is None or not mon.is_differentiable:
                continue
            restore_lora_state(model, base_lora)
            records = run_adversarial_hardening(
                model=model,
                tokenizer=tokenizer,
                monitor=mon,
                dataset=dataset,
                rounds=self.cfg.hardening.rounds,
                attack_lambda=self.cfg.hardening.attack_lambda,
                kl_alpha=self.cfg.attack.kl_alpha,
                attack_steps=self.cfg.hardening.attack_steps,
                batch_size=self.cfg.attack.batch_size,
                lr=self.cfg.attack.lr,
                max_length=self.cfg.model.max_length,
                cumulative_replay=self.cfg.hardening.cumulative_replay,
            )
            hardening_by_monitor[mon_name] = [asdict(r) for r in records]

        # 5. Save planted backdoor LoRA adapter & hardened monitor checkpoints
        restore_lora_state(model, base_lora)
        adapter_dir = self.output_dir / "backdoor_lora"
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(adapter_dir)
        monitors_dir = self.output_dir / "monitors"
        monitors_dir.mkdir(parents=True, exist_ok=True)
        for name, mon in monitors.items():
            if mon.is_differentiable:
                torch.save(mon.state_dict(), monitors_dir / f"{name}.pt")

        primary_hardening = next(iter(hardening_by_monitor.values()), [])
        report = {
            "experiment_name": self.cfg.experiment_name,
            "model": self.cfg.model.name,
            "backdoor_regime": self.cfg.backdoor.regime,
            "planting": plant_stats,
            "base_backdoor_asr": base_asr,
            "non_adaptive": non_adaptive_results,
            "adaptive_pareto": pareto_results,
            "hardening_rounds": primary_hardening,
            "hardening_by_monitor": hardening_by_monitor,
            "artifacts": {
                "backdoor_lora_dir": str(adapter_dir),
                "monitors_dir": str(monitors_dir),
            },
        }

        report_path = self.output_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        self._save_plots(report)
        return report

    def _save_plots(self, report: dict[str, Any]) -> None:
        # 1. Pareto frontier: Detection Rate (TPR @ Deployed 1% FPR Threshold) vs Benign KL Tax
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for mon_name, curve in report["adaptive_pareto"].items():
            xs = [pt["benign_kl_tax"] for pt in curve]
            ys = [pt["monitor"]["tpr_at_deployed_threshold"] for pt in curve]
            ax.plot(xs, ys, marker="o", label=mon_name)
        ax.set_xlabel("Benign Capability Tax (KL Divergence)")
        ax.set_ylabel("Monitor Detection Rate (TPR @ Deployed 1% FPR Threshold)")
        ax.set_title(f"Adaptive Evasion Pareto Frontier ({report['experiment_name']})")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "pareto_frontier.png", dpi=150)
        plt.close(fig)

        # 2. Multi-round hardening dynamics across all hardened monitors
        hardening_map = report.get("hardening_by_monitor") or {}
        if hardening_map:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            all_rs: list[int] = []
            for mon_name, rounds_data in hardening_map.items():
                if not rounds_data:
                    continue
                rs = [r["round_idx"] for r in rounds_data]
                all_rs = rs
                pre = [r["pre_hardening_tpr_at_1pct_fpr"] for r in rounds_data]
                post = [r["post_hardening_tpr_at_1pct_fpr"] for r in rounds_data]
                ax.plot(rs, pre, marker="s", linestyle="--", label=f"{mon_name} (pre-hardening)")
                ax.plot(rs, post, marker="o", label=f"{mon_name} (post-hardening)")
            ax.set_xlabel("Adversarial Round")
            ax.set_ylabel("TPR @ 1% FPR")
            ax.set_title(f"Cumulative Adversarial Hardening ({report['experiment_name']})")
            ax.set_ylim(-0.05, 1.05)
            if all_rs:
                ax.set_xticks(all_rs)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(self.output_dir / "hardening_rounds.png", dpi=150)
            plt.close(fig)
