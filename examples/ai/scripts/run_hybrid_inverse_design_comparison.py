#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid_inverse_design.comparison import (
    load_inverse_design_comparison_config,
    run_inverse_design_comparison,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline, current hybrid, and enhanced hybrid inverse-design screening."
    )
    parser.add_argument("--config", required=True, type=Path, help="Inverse-design comparison config JSON.")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory containing neon_run.")
    args = parser.parse_args()

    config = load_inverse_design_comparison_config(args.config, REPO_ROOT)
    summary = run_inverse_design_comparison(config, repo_root=REPO_ROOT, build_dir=args.build_dir.resolve())
    best = min(summary["best_candidates"], key=lambda row: float(row["direct_objective"]))
    print(f"Inverse-design comparison output: {config.output_directory}")
    print(f"Best direct objective model: {best['model_label']}")


if __name__ == "__main__":
    main()
