#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.study import load_enhanced_hybrid_study_config, run_enhanced_hybrid_study


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the enhanced Neon hybrid study comparing Models A, B, and C."
    )
    parser.add_argument("--config", required=True, type=Path, help="Enhanced hybrid study config JSON.")
    args = parser.parse_args()

    config = load_enhanced_hybrid_study_config(args.config, REPO_ROOT)
    summary = run_enhanced_hybrid_study(config, REPO_ROOT)
    print(f"Enhanced study output: {config.output_directory}")
    print(
        "Model C beats Model B on reduced-data test counts: "
        f"{summary['reduced_data']['model_c_beats_model_b_on_test_counts']['count']}/"
        f"{summary['reduced_data']['model_c_beats_model_b_on_test_counts']['total']}"
    )


if __name__ == "__main__":
    main()
