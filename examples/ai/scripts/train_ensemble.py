#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.ensemble.workflow import load_ensemble_training_config, train_ensemble_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a deep-ensemble surrogate in Neon.")
    parser.add_argument("--config", required=True, type=Path, help="Ensemble training config JSON.")
    args = parser.parse_args()

    config = load_ensemble_training_config(args.config, REPO_ROOT)
    summary = train_ensemble_from_config(config, REPO_ROOT)
    print(f"Ensemble manifest: {Path(summary['output_directory']) / 'ensemble_manifest.json'}")
    print(f"Members: {len(summary['member_checkpoints'])}")


if __name__ == "__main__":
    main()
