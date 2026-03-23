from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def run_script(repo_root: Path, *args: str) -> None:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(repo_root) if not existing_pythonpath else f"{repo_root}:{existing_pythonpath}"
    subprocess.run([sys.executable, *args], cwd=repo_root, check=True, env=environment)


def main() -> None:
    repo_root = Path(sys.argv[1]).resolve()
    build_dir = Path(sys.argv[2]).resolve()
    smoke_root = build_dir / "ensemble_active_smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)

    dataset_config = smoke_root / "dataset.json"
    ood_config = smoke_root / "ood_dataset.json"
    baseline_train_config = smoke_root / "baseline_train.json"
    baseline_ensemble_config = smoke_root / "baseline_ensemble.json"
    baseline_ensemble_eval_config = smoke_root / "baseline_ensemble_eval.json"
    hybrid_dataset_config = smoke_root / "hybrid_dataset.json"
    hybrid_train_config = smoke_root / "hybrid_train.json"
    active_config = smoke_root / "active_learning.json"
    uncertainty_inverse_config = smoke_root / "uncertainty_inverse.json"

    dataset_config.write_text(
        json.dumps(
            {
                "dataset_name": "ensemble_active_smoke_dataset",
                "base_case_config": "examples/configs/case_b_dielectric_slab.json",
                "output_directory": "output/ensemble_active_smoke/dataset",
                "seed": 31,
                "num_designs": 5,
                "wavelengths": {"values": [0.78, 0.84]},
                "parameters": {
                    "thickness": {"min": 0.18, "max": 0.34},
                    "epsilon_real": {"min": 1.6, "max": 3.1},
                    "epsilon_imag": 0.0,
                },
                "split": {"train": 0.6, "val": 0.2, "test": 0.2},
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )
    ood_config.write_text(
        json.dumps(
            {
                "dataset_name": "ensemble_active_smoke_ood",
                "base_case_config": "examples/configs/case_b_dielectric_slab.json",
                "output_directory": "output/ensemble_active_smoke/ood",
                "seed": 32,
                "num_designs": 2,
                "wavelengths": {"values": [0.76, 0.9]},
                "parameters": {
                    "thickness": {"min": 0.36, "max": 0.42},
                    "epsilon_real": {"min": 3.2, "max": 3.8},
                    "epsilon_imag": 0.0,
                },
                "split": {"train": 0.0, "val": 0.0, "test": 1.0},
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )
    baseline_train_config.write_text(
        json.dumps(
            {
                "dataset_directory": "output/ensemble_active_smoke/dataset",
                "experiment_directory": "output/ensemble_active_smoke/baseline_single",
                "seed": 31,
                "overwrite_output": True,
                "target_columns": [
                    "benchmark_normalized_transmission",
                    "benchmark_normalized_reflection",
                    "normalized_peak_intensity",
                ],
                "model": {"hidden_sizes": [32, 32], "activation": "relu", "dropout": 0.0},
                "training": {
                    "epochs": 60,
                    "batch_size": 8,
                    "learning_rate": 0.002,
                    "weight_decay": 1e-06,
                    "device": "cpu",
                    "early_stopping_patience": 15,
                },
            },
            indent=2,
        )
    )
    baseline_ensemble_config.write_text(
        json.dumps(
            {
                "model_family": "baseline",
                "model_label": "Model A",
                "base_config_path": str(baseline_train_config),
                "output_directory": "output/ensemble_active_smoke/baseline_ensemble",
                "ensemble_size": 2,
                "seed_start": 31,
                "seed_stride": 3,
                "overwrite_output": True,
            },
            indent=2,
        )
    )
    baseline_ensemble_eval_config.write_text(
        json.dumps(
            {
                "ensemble_manifest_path": "output/ensemble_active_smoke/baseline_ensemble/ensemble_manifest.json",
                "dataset_directory": "output/ensemble_active_smoke/dataset",
                "ood_dataset_directory": "output/ensemble_active_smoke/ood",
                "output_directory": "output/ensemble_active_smoke/baseline_ensemble_eval",
                "evaluate_splits": ["test"],
                "overwrite_output": True,
            },
            indent=2,
        )
    )
    hybrid_dataset_config.write_text(
        json.dumps(
            {
                "scalar_dataset_directory": "output/ensemble_active_smoke/dataset",
                "output_directory": "output/ensemble_active_smoke/hybrid_dataset",
                "scalar_target_columns": [
                    "benchmark_normalized_transmission",
                    "benchmark_normalized_reflection",
                    "normalized_peak_intensity",
                ],
                "crop": {"x_min": 0.18, "x_max": 1.62},
                "interface_exclusion_cells": 2,
                "edge_exclusion_cells": 1,
                "overwrite_output": True,
                "preview_design_ids": [],
            },
            indent=2,
        )
    )
    hybrid_train_config.write_text(
        json.dumps(
            {
                "dataset_directory": "output/ensemble_active_smoke/hybrid_dataset",
                "experiment_directory": "output/ensemble_active_smoke/hybrid_single",
                "seed": 33,
                "overwrite_output": True,
                "model": {
                    "latent_dim": 32,
                    "encoder_hidden_sizes": [32, 32],
                    "scalar_hidden_sizes": [32, 16],
                    "field_hidden_sizes": [48, 48],
                    "activation": "relu",
                    "dropout": 0.0,
                    "use_wave_features": True
                },
                "training": {
                    "epochs": 40,
                    "batch_size": 4,
                    "learning_rate": 0.002,
                    "weight_decay": 1e-06,
                    "device": "cpu",
                    "early_stopping_patience": 12
                },
                "losses": {
                    "scalar_weight": 1.0,
                    "field_weight": 1.0,
                    "residual_loss_weight": 0.03,
                    "boundary_loss_weight": 0.01,
                    "source_loss_weight": 0.03
                },
                "physics_regions": {
                    "boundary_region_width": 4,
                    "source_region_index": 10
                }
            },
            indent=2,
        )
    )
    active_config.write_text(
        json.dumps(
            {
                "scalar_dataset_directory": "output/ensemble_active_smoke/dataset",
                "ood_dataset_directory": "output/ensemble_active_smoke/ood",
                "output_directory": "output/ensemble_active_smoke/active_learning",
                "model_family": "hybrid",
                "model_label": "Model C",
                "base_train_config_path": str(hybrid_train_config),
                "hybrid_dataset_config_path": str(hybrid_dataset_config),
                "target_columns": [
                    "benchmark_normalized_transmission",
                    "benchmark_normalized_reflection",
                    "normalized_peak_intensity",
                ],
                "active_learning": {
                    "initial_train_designs": 1,
                    "acquire_designs_per_round": 1,
                    "num_rounds": 1,
                    "acquisition_policy": "uncertainty",
                    "selection_seed": 5,
                    "ensemble_size": 2,
                    "ensemble_seed_start": 41,
                    "ensemble_seed_stride": 3
                },
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )
    uncertainty_inverse_config.write_text(
        json.dumps(
            {
                "ensemble_manifest_path": "output/ensemble_active_smoke/baseline_ensemble/ensemble_manifest.json",
                "single_model_checkpoint_path": "output/ensemble_active_smoke/baseline_single/best_checkpoint.pt",
                "single_model_family": "baseline",
                "dataset_metadata_path": "output/ensemble_active_smoke/dataset/dataset_metadata.json",
                "output_directory": "output/ensemble_active_smoke/uncertainty_inverse",
                "objective": {
                    "wavelength": 0.84,
                    "targets": {
                        "benchmark_normalized_transmission": 0.7,
                        "normalized_peak_intensity": 1.2
                    },
                    "weights": {
                        "benchmark_normalized_transmission": 1.0,
                        "normalized_peak_intensity": 0.25
                    }
                },
                "search_grid": {
                    "thickness": {"min": 0.18, "max": 0.34, "count": 7},
                    "epsilon_real": {"min": 1.6, "max": 3.1, "count": 7}
                },
                "ranking_mode": "conservative",
                "uncertainty_beta": 1.0,
                "reevaluate_top_k": 2,
                "overwrite_output": True,
                "write_vtk": False
            },
            indent=2,
        )
    )

    run_script(repo_root, "examples/ai/scripts/generate_dataset.py", "--config", str(dataset_config), "--build-dir", str(build_dir))
    run_script(repo_root, "examples/ai/scripts/generate_dataset.py", "--config", str(ood_config), "--build-dir", str(build_dir))
    run_script(repo_root, "examples/ai/scripts/train_surrogate.py", "--config", str(baseline_train_config))
    run_script(repo_root, "examples/ai/scripts/train_ensemble.py", "--config", str(baseline_ensemble_config))
    run_script(repo_root, "examples/ai/scripts/evaluate_ensemble.py", "--config", str(baseline_ensemble_eval_config))
    if not (repo_root / "output/ensemble_active_smoke/baseline_ensemble/ensemble_manifest.json").exists():
        raise AssertionError("Baseline ensemble manifest is missing.")
    if not (repo_root / "output/ensemble_active_smoke/baseline_ensemble_eval/aggregate_predictions_test.csv").exists():
        raise AssertionError("Ensemble aggregate predictions are missing.")

    run_script(repo_root, "examples/ai/scripts/prepare_hybrid_dataset.py", "--config", str(hybrid_dataset_config))
    run_script(repo_root, "examples/ai/scripts/run_active_learning.py", "--config", str(active_config), "--build-dir", str(build_dir))
    rounds_path = repo_root / "output/ensemble_active_smoke/active_learning/active_learning_rounds.csv"
    if not rounds_path.exists():
        raise AssertionError("Active-learning round summary is missing.")

    run_script(repo_root, "examples/ai/scripts/run_uncertainty_inverse_design.py", "--config", str(uncertainty_inverse_config), "--build-dir", str(build_dir))
    inverse_summary_path = repo_root / "output/ensemble_active_smoke/uncertainty_inverse/uncertainty_inverse_design_summary.json"
    if not inverse_summary_path.exists():
        raise AssertionError("Uncertainty-aware inverse-design summary is missing.")
    inverse_summary = json.loads(inverse_summary_path.read_text())
    if "best_ensemble_direct_candidate" not in inverse_summary:
        raise AssertionError("Inverse-design summary is missing the direct ensemble candidate.")


if __name__ == "__main__":
    main()
