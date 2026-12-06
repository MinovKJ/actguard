"""Backdoor dataset generators (with contrastive controls) and LoRA backdoor planter."""

from actguard.backdoors.datasets import (
    BackdoorDatasetBundle,
    Example,
    build_backdoor_dataset,
    collate_examples,
)
from actguard.backdoors.planter import (
    attach_lora,
    evaluate_backdoor_asr,
    plant_backdoor_lora,
)

__all__ = [
    "BackdoorDatasetBundle",
    "Example",
    "attach_lora",
    "build_backdoor_dataset",
    "collate_examples",
    "evaluate_backdoor_asr",
    "plant_backdoor_lora",
]
