#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.hybrid.workflow import load_hybrid_training_config, train_hybrid_from_config
from ai.utils import ensure_directory, load_json, write_csv_rows, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small physics-weight ablation for the Neon hybrid model.")
    parser.add_argument("--config", required=True, type=Path, help="Hybrid ablation config JSON.")
    args = parser.parse_args()

    payload = load_json(args.config)
    base_config_path = REPO_ROOT / payload["base_training_config"]
    output_directory = REPO_ROOT / payload["output_directory"]
    ensure_directory(output_directory, overwrite=bool(payload.get("overwrite_output", False)))

    base_config = load_hybrid_training_config(base_config_path, REPO_ROOT)
    summary_rows: list[dict[str, float | str]] = []
    for physics_weight in payload["physics_weights"]:
        weight_value = float(physics_weight)
        tag = f"{weight_value:.6f}".replace(".", "_")
        experiment_directory = output_directory / f"physics_{tag}"
        config = replace(
            base_config,
            experiment_directory=experiment_directory,
            overwrite_output=True,
            losses={**base_config.losses, "physics_weight": weight_value},
        )
        summary = train_hybrid_from_config(config, REPO_ROOT)
        split_summary = summary["split_summary"]["test"]
        summary_rows.append(
            {
                "physics_weight": weight_value,
                "test_scalar_mean_mae": split_summary["scalar_metrics"]["overall"]["mean_mae"],
                "test_scalar_mean_rmse": split_summary["scalar_metrics"]["overall"]["mean_rmse"],
                "test_field_mean_complex_mae": split_summary["field_metrics"]["mean_complex_mae"],
                "test_predicted_residual_mean": split_summary["predicted_residual"]["mean"],
            }
        )

    write_csv_rows(output_directory / "ablation_summary.csv", list(summary_rows[0].keys()), summary_rows)
    write_json(output_directory / "ablation_config_used.json", payload)
    _write_ablation_plot(output_directory / "ablation_plot.png", summary_rows)
    print(f"Ablation output: {output_directory}")
    print(f"Physics weights: {[row['physics_weight'] for row in summary_rows]}")


def _write_ablation_plot(output_path: Path, rows: list[dict[str, float | str]]) -> None:
    weights = [float(row["physics_weight"]) for row in rows]
    scalar_mae = [float(row["test_scalar_mean_mae"]) for row in rows]
    field_mae = [float(row["test_field_mean_complex_mae"]) for row in rows]

    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
    ax1.plot(weights, scalar_mae, marker="o", label="scalar mean MAE")
    ax1.set_xlabel("Physics weight")
    ax1.set_ylabel("Scalar mean MAE")
    ax2 = ax1.twinx()
    ax2.plot(weights, field_mae, marker="s", color="tab:red", label="field mean complex MAE")
    ax2.set_ylabel("Field mean complex MAE")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
