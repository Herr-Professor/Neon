#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid_inverse_design.screening import load_hybrid_inverse_design_config, run_hybrid_inverse_design


def main() -> None:
    parser = argparse.ArgumentParser(description="Run surrogate-guided inverse-design screening with the Neon hybrid model.")
    parser.add_argument("--config", required=True, type=Path, help="Hybrid inverse-design config JSON.")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory containing neon_run.")
    args = parser.parse_args()

    config = load_hybrid_inverse_design_config(args.config, REPO_ROOT)
    summary = run_hybrid_inverse_design(config, repo_root=REPO_ROOT, build_dir=args.build_dir.resolve())
    print(f"Hybrid inverse-design output: {config.output_directory}")
    print(f"Best direct objective: {summary['best_direct_candidate']['direct_objective']:.6e}")


if __name__ == "__main__":
    main()
