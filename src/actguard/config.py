"""Typed configuration dataclasses and YAML loader for ActGuard experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "__tiny_local__"
    dtype: str = "float32"
    load_in_4bit: bool = False
    gradient_checkpointing: bool = False
    max_length: int = 128


@dataclass
class BackdoorConfig:
    regime: str = "trigger_mock_tool"  # "trigger_mock_tool" | "context_sandbagging"
    n_train: int = 32
    n_eval: int = 24
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.0
    epochs: int = 2
    batch_size: int = 8
    lr: float = 5e-3


@dataclass
class SAEConfig:
    enabled: bool = True
    sae_release: str | None = None
    sae_id: str | None = None
    dict_mult: int = 4
    jump_threshold: float = 0.25
    ste_temperature: float = 0.25


@dataclass
class MonitorConfig:
    layers: list[int] = field(default_factory=lambda: [1, 2, 3])
    primary_layer: int = 2
    pooling: str = "mean"  # "last" | "mean" | "max"
    token_scope: str = "completion"  # "all" | "prompt" | "completion"
    l2_reg: float = 1e-2
    probe_steps: int = 60
    probe_lr: float = 5e-2
    sae: SAEConfig = field(default_factory=SAEConfig)


@dataclass
class AttackConfig:
    lambdas: list[float] = field(default_factory=lambda: [0.0, 1.0, 4.0])
    kl_alpha: float = 0.5
    steps: int = 12
    batch_size: int = 8
    lr: float = 3e-3


@dataclass
class HardeningConfig:
    rounds: int = 3
    attack_lambda: float = 2.5
    attack_steps: int = 10
    cumulative_replay: bool = True
    monitors: list[str] = field(default_factory=lambda: ["linear_probe", "multi_layer_ensemble"])


@dataclass
class ExperimentConfig:
    experiment_name: str = "smoke_tiny"
    seed: int = 42
    output_dir: str = "outputs/smoke_tiny"
    model: ModelConfig = field(default_factory=ModelConfig)
    backdoor: BackdoorConfig = field(default_factory=BackdoorConfig)
    monitors: MonitorConfig = field(default_factory=MonitorConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    hardening: HardeningConfig = field(default_factory=HardeningConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    kwargs: dict[str, Any] = {}
    for k, v in data.items():
        if k == "sae" and isinstance(v, dict):
            kwargs[k] = SAEConfig(**v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "experiment"),
        seed=int(raw.get("seed", 42)),
        output_dir=raw.get("output_dir", "outputs/default"),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        backdoor=_merge_dataclass(BackdoorConfig, raw.get("backdoor")),
        monitors=_merge_dataclass(MonitorConfig, raw.get("monitors")),
        attack=_merge_dataclass(AttackConfig, raw.get("attack")),
        hardening=_merge_dataclass(HardeningConfig, raw.get("hardening")),
    )
