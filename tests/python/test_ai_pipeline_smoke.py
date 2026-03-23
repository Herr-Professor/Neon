from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def run_script(repo_root: Path, *args: str) -> None:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(repo_root) if not existing_pythonpath else f"{repo_root}:{existing_pythonpath}"
    )
    subprocess.run(
        [sys.executable, *args],
        cwd=repo_root,
        check=True,
        env=environment,
    )


def main() -> None:
    repo_root = Path(sys.argv[1]).resolve()
    build_dir = Path(sys.argv[2]).resolve()
    smoke_root = build_dir / "ai_smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)

    dataset_config = smoke_root / "dataset.json"
    ood_config = smoke_root / "ood_dataset.json"
    train_config = smoke_root / "train.json"
    eval_config = smoke_root / "eval.json"
    inverse_config = smoke_root / "inverse.json"

    dataset_directory = repo_root / "output/ai_smoke/dataset"
    experiment_directory = repo_root / "output/ai_smoke/experiment"
    evaluation_directory = repo_root / "output/ai_smoke/evaluation"
    inverse_directory = repo_root / "output/ai_smoke/inverse"

    dataset_config.write_text(
        json.dumps(
            {
                "dataset_name": "ai_smoke_dataset",
                "base_case_config": "examples/configs/case_b_dielectric_slab.json",
                "output_directory": "output/ai_smoke/dataset",
                "seed": 5,
                "num_designs": 5,
                "wavelengths": {"values": [0.76, 0.82, 0.88]},
                "parameters": {
                    "thickness": {"min": 0.16, "max": 0.38},
                    "epsilon_real": {"min": 1.6, "max": 3.4},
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
                "dataset_name": "ai_smoke_ood",
                "base_case_config": "examples/configs/case_b_dielectric_slab.json",
                "output_directory": "output/ai_smoke/ood",
                "seed": 6,
                "num_designs": 2,
                "wavelengths": {"values": [0.68, 0.96]},
                "parameters": {
                    "thickness": {"min": 0.44, "max": 0.52},
                    "epsilon_real": {"min": 3.8, "max": 4.4},
                    "epsilon_imag": 0.0,
                },
                "split": {"train": 0.0, "val": 0.0, "test": 1.0},
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )
    train_config.write_text(
        json.dumps(
            {
                "dataset_directory": "output/ai_smoke/dataset",
                "experiment_directory": "output/ai_smoke/experiment",
                "seed": 5,
                "overwrite_output": True,
                "model": {"hidden_sizes": [32, 32], "activation": "relu", "dropout": 0.0},
                "training": {
                    "epochs": 80,
                    "batch_size": 8,
                    "learning_rate": 0.002,
                    "weight_decay": 1e-06,
                    "device": "cpu",
                    "early_stopping_patience": 20,
                },
            },
            indent=2,
        )
    )
    eval_config.write_text(
        json.dumps(
            {
                "checkpoint_path": "output/ai_smoke/experiment/best_checkpoint.pt",
                "dataset_directory": "output/ai_smoke/dataset",
                "ood_dataset_directory": "output/ai_smoke/ood",
                "output_directory": "output/ai_smoke/evaluation",
                "evaluate_splits": ["test"],
                "overwrite_output": True,
            },
            indent=2,
        )
    )
    inverse_config.write_text(
        json.dumps(
            {
                "checkpoint_path": "output/ai_smoke/experiment/best_checkpoint.pt",
                "dataset_metadata_path": "output/ai_smoke/dataset/dataset_metadata.json",
                "output_directory": "output/ai_smoke/inverse",
                "objective": {
                    "wavelength": 0.82,
                    "targets": {
                        "normalized_transmission": 0.7,
                        "normalized_peak_intensity": 1.5,
                    },
                    "weights": {
                        "normalized_transmission": 1.0,
                        "normalized_peak_intensity": 0.3,
                    },
                },
                "search_grid": {
                    "thickness": {"min": 0.16, "max": 0.38, "count": 11},
                    "epsilon_real": {"min": 1.6, "max": 3.4, "count": 11},
                },
                "reevaluate_top_k": 3,
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )

    run_script(repo_root, "examples/ai/scripts/generate_dataset.py", "--config", str(dataset_config), "--build-dir", str(build_dir))
    with (dataset_directory / "dataset.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 15:
        raise AssertionError(f"Expected 15 dataset rows, found {len(rows)}.")
    for column in ["benchmark_proxy_total", "benchmark_normalized_transmission", "benchmark_normalized_reflection"]:
        if column not in rows[0]:
            raise AssertionError(f"Dataset row is missing {column}.")
    metadata = json.loads((dataset_directory / "dataset_metadata.json").read_text())
    if "available_target_sets" not in metadata:
        raise AssertionError("Dataset metadata is missing available_target_sets.")
    if "benchmark_target_columns" not in metadata:
        raise AssertionError("Dataset metadata is missing benchmark_target_columns.")

    run_script(repo_root, "examples/ai/scripts/generate_dataset.py", "--config", str(ood_config), "--build-dir", str(build_dir))
    run_script(repo_root, "examples/ai/scripts/train_surrogate.py", "--config", str(train_config))
    if not (experiment_directory / "best_checkpoint.pt").exists():
        raise AssertionError("Training did not create a checkpoint.")

    run_script(repo_root, "examples/ai/scripts/evaluate_surrogate.py", "--config", str(eval_config))
    evaluation_summary = json.loads((evaluation_directory / "evaluation_summary.json").read_text())
    if evaluation_summary["ood_probe"] is None:
        raise AssertionError("Expected OOD evaluation results.")
    if evaluation_summary["ood_probe"]["all_samples_in_training_domain"]:
        raise AssertionError("Expected OOD samples to be flagged outside the training domain.")
    if not (evaluation_directory / "predictions_test.csv").exists():
        raise AssertionError("Inference output is missing.")

    run_script(repo_root, "examples/ai/scripts/run_inverse_design.py", "--config", str(inverse_config), "--build-dir", str(build_dir))
    if not (inverse_directory / "reevaluated_candidates.csv").exists():
        raise AssertionError("Inverse design did not produce reevaluated candidates.")
    inverse_summary = json.loads((inverse_directory / "inverse_design_summary.json").read_text())
    if "best_direct_candidate" not in inverse_summary:
        raise AssertionError("Inverse-design summary is missing the direct validation result.")


if __name__ == "__main__":
    main()
