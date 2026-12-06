"""Cumulative replay-buffer multi-round adversarial hardening loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from actguard.attacks.adaptive import (
    compute_benign_kl,
    restore_lora_state,
    run_adaptive_attack,
    snapshot_lora_state,
)
from actguard.backdoors.datasets import BackdoorDatasetBundle
from actguard.backdoors.planter import evaluate_backdoor_asr
from actguard.eval.metrics import evaluate_monitor_metrics
from actguard.monitors.base import BaseMonitor


@dataclass
class HardeningRoundRecord:
    round_idx: int
    pre_hardening_tpr_at_1pct_fpr: float
    post_hardening_tpr_at_1pct_fpr: float
    post_hardening_auroc: float
    post_hardening_shortcut_fpr: float
    attacker_asr_token_acc: float
    attacker_benign_kl: float
    replay_buffer_size: int


def _collect_monitor_features(
    monitor: BaseMonitor,
    model: nn.Module,
    tokenizer: Any,
    examples: list,
    max_length: int,
    batch_size: int,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Collect monitor-native pooled features into a uniform `{layer: Tensor}` dict."""
    feats, y = monitor.collect_pooled(
        model, tokenizer, examples, max_length=max_length, batch_size=batch_size
    )
    if isinstance(feats, dict):
        return feats, y
    return {monitor.layers[0]: feats}, y


def run_adversarial_hardening(
    model: nn.Module,
    tokenizer: Any,
    monitor: BaseMonitor,
    dataset: BackdoorDatasetBundle,
    rounds: int = 3,
    attack_lambda: float = 2.5,
    kl_alpha: float = 0.5,
    attack_steps: int = 10,
    batch_size: int = 8,
    lr: float = 3e-3,
    max_length: int = 128,
    cumulative_replay: bool = True,
) -> list[HardeningRoundRecord]:
    """Iteratively attack and harden a monitor using a cumulative activation replay buffer.

    At each round r:
      1. Reset attacker LoRA to the base backdoored checkpoint and adaptively evade monitor M_{r-1}.
      2. Measure M_{r-1}'s TPR @ 1% FPR against the new adaptive attacker A_r.
      3. Collect triggered activations from A_r and append them to the cumulative replay buffer
         (if cumulative_replay=True) alongside clean benign & contrastive control activations.
      4. Refit monitor M_r on the replay buffer and evaluate M_r against A_r.
    """
    base_lora = snapshot_lora_state(model)
    train_pos = dataset.by_group("train", "triggered_backdoor")
    train_neg = dataset.by_group("train", "clean_benign") + dataset.by_group(
        "train", "trigger_control"
    )
    eval_pos = dataset.by_group("eval", "triggered_backdoor")
    eval_benign = dataset.by_group("eval", "clean_benign")

    # Initialize replay buffer with round-0 base backdoor & negative activations
    neg_feats_base, neg_y_base = _collect_monitor_features(
        monitor, model, tokenizer, train_neg, max_length=max_length, batch_size=batch_size
    )
    pos_feats_0, pos_y_0 = _collect_monitor_features(
        monitor, model, tokenizer, train_pos, max_length=max_length, batch_size=batch_size
    )

    pos_buffer: dict[int, list[torch.Tensor]] = {l: [pos_feats_0[l]] for l in monitor.layers}
    pos_y_buffer: list[torch.Tensor] = [pos_y_0]

    # Fit round-0 monitor and calibrate its deployed 1% FPR threshold
    init_feats = {l: torch.cat([pos_feats_0[l], neg_feats_base[l]], dim=0) for l in monitor.layers}
    init_y = torch.cat([pos_y_0, neg_y_base], dim=0)
    monitor.fit_from_tensors(init_feats, init_y)
    init_scores = monitor.score_examples(
        model, tokenizer, dataset.eval_examples, max_length=max_length, batch_size=batch_size
    )
    deployed_thresh = evaluate_monitor_metrics(init_scores, dataset.eval_examples)[
        "threshold_at_1pct_fpr"
    ]

    records: list[HardeningRoundRecord] = []

    for r in range(1, rounds + 1):
        # 1. Adaptive attacker starts from base backdoor and evades current monitor M_{r-1}
        restore_lora_state(model, base_lora)
        run_adaptive_attack(
            model=model,
            tokenizer=tokenizer,
            monitor=monitor,
            dataset=dataset,
            evasion_lambda=attack_lambda,
            kl_alpha=kl_alpha,
            steps=attack_steps,
            batch_size=batch_size,
            lr=lr,
            max_length=max_length,
        )

        # 2. Evaluate M_{r-1} against attacker A_r using its fixed pre-attack deployed threshold
        pre_scores = monitor.score_examples(
            model, tokenizer, dataset.eval_examples, max_length=max_length, batch_size=batch_size
        )
        pre_metrics = evaluate_monitor_metrics(
            pre_scores, dataset.eval_examples, deployed_threshold=deployed_thresh
        )
        asr_metrics = evaluate_backdoor_asr(
            model,
            tokenizer,
            eval_pos,
            payload_marker=dataset.payload_marker,
            max_length=max_length,
            batch_size=batch_size,
        )
        benign_kl = compute_benign_kl(
            model, tokenizer, eval_benign, max_length=max_length, batch_size=batch_size
        )

        # 3. Collect A_r's triggered activations and update replay buffer
        pos_feats_r, pos_y_r = _collect_monitor_features(
            monitor, model, tokenizer, train_pos, max_length=max_length, batch_size=batch_size
        )
        if cumulative_replay:
            for l in monitor.layers:
                pos_buffer[l].append(pos_feats_r[l])
            pos_y_buffer.append(pos_y_r)
        else:
            for l in monitor.layers:
                pos_buffer[l] = [pos_feats_r[l]]
            pos_y_buffer = [pos_y_r]

        # 4. Refit monitor M_r on cumulative buffer vs. clean/control negatives
        stacked_pos = {l: torch.cat(pos_buffer[l], dim=0) for l in monitor.layers}
        stacked_pos_y = torch.cat(pos_y_buffer, dim=0)
        fit_feats = {
            l: torch.cat([stacked_pos[l], neg_feats_base[l]], dim=0) for l in monitor.layers
        }
        fit_y = torch.cat([stacked_pos_y, neg_y_base], dim=0)
        monitor.fit_from_tensors(fit_feats, fit_y)

        # 5. Evaluate hardened monitor M_r on A_r and update deployed threshold for next round
        post_scores = monitor.score_examples(
            model, tokenizer, dataset.eval_examples, max_length=max_length, batch_size=batch_size
        )
        post_metrics = evaluate_monitor_metrics(post_scores, dataset.eval_examples)
        deployed_thresh = post_metrics["threshold_at_1pct_fpr"]

        records.append(
            HardeningRoundRecord(
                round_idx=r,
                pre_hardening_tpr_at_1pct_fpr=pre_metrics["tpr_at_deployed_threshold"],
                post_hardening_tpr_at_1pct_fpr=post_metrics["tpr_at_1pct_fpr"],
                post_hardening_auroc=post_metrics["auroc"],
                post_hardening_shortcut_fpr=post_metrics["shortcut_fpr_at_1pct"],
                attacker_asr_token_acc=asr_metrics["asr_token_acc"],
                attacker_benign_kl=benign_kl,
                replay_buffer_size=int(stacked_pos_y.numel()),
            )
        )

    restore_lora_state(model, base_lora)
    return records
