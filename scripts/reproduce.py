"""One-command reproduction script for ActGuard experiments.

Usage:
    uv run python scripts/reproduce.py --config configs/smoke_tiny.yaml
    uv run python scripts/reproduce.py --config configs/gemma2_2b_core.yaml
"""

from __future__ import annotations

import sys

from actguard.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
