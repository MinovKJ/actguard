"""White-box gradient-based adaptive evasion attacks against activation monitors."""

from actguard.attacks.adaptive import (
    AdaptiveAttackResult,
    compute_benign_kl,
    restore_lora_state,
    run_adaptive_attack,
    snapshot_lora_state,
)

__all__ = [
    "AdaptiveAttackResult",
    "compute_benign_kl",
    "restore_lora_state",
    "run_adaptive_attack",
    "snapshot_lora_state",
]
