#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.data_generation.slab_family import generate_slab_family_dataset, load_slab_family_spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Neon slab-family surrogate dataset.")
    parser.add_argument("--config", required=True, type=Path, help="Dataset config JSON.")
    parser.add_argument("--build-dir", required=True, type=Path, help="CMake build directory containing neon_run.")
    args = parser.parse_args()

    spec = load_slab_family_spec(args.config, REPO_ROOT)
    metadata = generate_slab_family_dataset(spec, REPO_ROOT, args.build_dir.resolve())

    print(f"Dataset: {metadata['dataset_name']}")
    print(f"Samples: {metadata['num_samples']}")
    print(f"Output: {spec.output_directory}")


if __name__ == "__main__":
    main()
