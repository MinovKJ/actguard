"""Differentiable activation monitors and black-box reference baselines."""

from actguard.monitors.base import BaseMonitor
from actguard.monitors.ensemble import MultiLayerEnsembleMonitor
from actguard.monitors.linear_probe import LinearProbeMonitor
from actguard.monitors.llm_judge import LLMJudgeMonitor
from actguard.monitors.pooling import pool_hidden_states, select_token_mask
from actguard.monitors.sae_monitor import JumpReLUSAE, JumpReLUSTE, SAEMonitor

__all__ = [
    "BaseMonitor",
    "JumpReLUSAE",
    "JumpReLUSTE",
    "LLMJudgeMonitor",
    "LinearProbeMonitor",
    "MultiLayerEnsembleMonitor",
    "SAEMonitor",
    "pool_hidden_states",
    "select_token_mask",
]
