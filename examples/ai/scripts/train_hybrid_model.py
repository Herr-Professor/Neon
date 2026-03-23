#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.workflow import load_hybrid_training_config, train_hybrid_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Neon hybrid centerline model.")
    parser.add_argument("--config", required=True, type=Path, help="Hybrid training config JSON.")
    args = parser.parse_args()

    config = load_hybrid_training_config(args.config, REPO_ROOT)
    summary = train_hybrid_from_config(config, REPO_ROOT)
    print(f"Checkpoint: {summary['checkpoint_path']}")
    print(f"Best epoch: {summary['best_epoch']}")
    print(f"Best validation loss: {summary['best_val_total']:.6e}")


if __name__ == "__main__":
    main()
