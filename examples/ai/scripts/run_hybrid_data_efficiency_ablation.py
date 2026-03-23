#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.ablation import load_hybrid_ablation_config, run_hybrid_ablation_study


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a baseline-vs-hybrid ablation over train-set size and physics-loss weight."
    )
    parser.add_argument("--config", required=True, type=Path, help="Ablation config JSON.")
    args = parser.parse_args()

    config = load_hybrid_ablation_config(args.config, REPO_ROOT)
    summary = run_hybrid_ablation_study(config, REPO_ROOT)
    print(f"Ablation output: {config.output_directory}")
    print(
        "Hybrid better than baseline on test runs: "
        f"{summary['hybrid_beats_baseline_on_test_runs']['count']}/"
        f"{summary['hybrid_beats_baseline_on_test_runs']['total']}"
    )
    print(
        "Hybrid better than baseline on OOD runs: "
        f"{summary['hybrid_beats_baseline_on_ood_runs']['count']}/"
        f"{summary['hybrid_beats_baseline_on_ood_runs']['total']}"
    )


if __name__ == "__main__":
    main()
