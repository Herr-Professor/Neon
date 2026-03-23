#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.dataset import load_hybrid_prep_config, prepare_hybrid_centerline_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a reduced centerline hybrid dataset from a Neon slab dataset.")
    parser.add_argument("--config", required=True, type=Path, help="Hybrid dataset prep config JSON.")
    args = parser.parse_args()

    config = load_hybrid_prep_config(args.config, REPO_ROOT)
    metadata = prepare_hybrid_centerline_dataset(config, REPO_ROOT)
    print(f"Hybrid dataset: {config.output_directory}")
    print(f"Samples: {metadata['num_samples']}")
    print(f"Centerline points: {metadata['num_points_per_centerline']}")


if __name__ == "__main__":
    main()
