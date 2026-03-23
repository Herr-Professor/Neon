#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.training.workflow import load_training_config, train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Neon ANN surrogate on a generated dataset.")
    parser.add_argument("--config", required=True, type=Path, help="Training config JSON.")
    args = parser.parse_args()

    config = load_training_config(args.config, REPO_ROOT)
    summary = train_from_config(config, REPO_ROOT)

    print(f"Checkpoint: {summary['checkpoint_path']}")
    print(f"Best epoch: {summary['best_epoch']}")
    print(f"Best validation loss: {summary['best_val_loss']:.6e}")


if __name__ == "__main__":
    main()
