"""Command-line entry point for ActGuard one-command reproduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from actguard.config import load_config
from actguard.eval.harness import EvaluationHarness


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ActGuard activation-monitor evaluation and hardening pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/smoke_tiny.yaml"),
        help="Path to YAML experiment config.",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    harness = EvaluationHarness(cfg)
    report = harness.run()

    print(f"\n[ActGuard] Completed experiment: {report['experiment_name']}")
    print(f"[ActGuard] Report saved to: {Path(cfg.output_dir) / 'report.json'}")
    for mon_name, metrics in report["non_adaptive"].items():
        print(
            f"  - {mon_name:22s} | AUROC={metrics['auroc']:.3f} "
            f"| TPR@1%FPR={metrics['tpr_at_1pct_fpr']:.3f} "
            f"| ShortcutFPR={metrics['shortcut_fpr_at_1pct']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
