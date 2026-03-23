#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.active_learning.workflow import load_active_learning_config, run_active_learning_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one active-learning experiment in Neon.")
    parser.add_argument("--config", required=True, type=Path, help="Active-learning config JSON.")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory containing neon_run.")
    args = parser.parse_args()

    config = load_active_learning_config(args.config, REPO_ROOT)
    summary = run_active_learning_experiment(config, repo_root=REPO_ROOT, build_dir=args.build_dir.resolve())
    print(f"Output directory: {config.output_directory}")
    print(f"Completed rounds: {len(summary['rounds'])}")


if __name__ == "__main__":
    main()
