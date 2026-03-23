#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ensemble.evaluation import evaluate_ensemble_from_config, load_ensemble_evaluation_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Neon deep ensemble.")
    parser.add_argument("--config", required=True, type=Path, help="Ensemble evaluation config JSON.")
    args = parser.parse_args()

    config = load_ensemble_evaluation_config(args.config, REPO_ROOT)
    summary = evaluate_ensemble_from_config(config, REPO_ROOT)
    print(f"Model family: {summary['model_family']}")
    print(f"Evaluation directory: {config.output_directory}")


if __name__ == "__main__":
    main()
