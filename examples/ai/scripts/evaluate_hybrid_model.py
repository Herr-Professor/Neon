#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.evaluation import evaluate_hybrid_from_config, load_hybrid_evaluation_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Neon hybrid centerline model.")
    parser.add_argument("--config", required=True, type=Path, help="Hybrid evaluation config JSON.")
    args = parser.parse_args()

    config = load_hybrid_evaluation_config(args.config, REPO_ROOT)
    summary = evaluate_hybrid_from_config(config, REPO_ROOT)
    print(f"Hybrid evaluation directory: {config.output_directory}")
    print(f"Evaluated splits: {[entry['label'] for entry in summary['evaluated_splits']]}")
    if summary["ood_probe"] is not None:
        print(f"OOD warning: {summary['ood_probe'].get('warning', 'none')}")


if __name__ == "__main__":
    main()
