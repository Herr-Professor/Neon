#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.active_learning.study import load_active_learning_study_config, run_active_learning_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Neon passive-vs-active A/B/C study.")
    parser.add_argument("--config", required=True, type=Path, help="Study config JSON.")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory containing neon_run.")
    args = parser.parse_args()

    config = load_active_learning_study_config(args.config, REPO_ROOT)
    summary = run_active_learning_study(config, repo_root=REPO_ROOT, build_dir=args.build_dir.resolve())
    print(f"Study output: {config.output_directory}")
    print(f"Runs completed: {summary['num_runs']}")


if __name__ == "__main__":
    main()
