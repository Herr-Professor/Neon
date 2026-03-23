from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def run_script(repo_root: Path, *args: str) -> None:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(repo_root) if not existing_pythonpath else f"{repo_root}:{existing_pythonpath}"
    subprocess.run([sys.executable, *args], cwd=repo_root, check=True, env=environment)


def main() -> None:
    repo_root = Path(sys.argv[1]).resolve()
    build_dir = Path(sys.argv[2]).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    smoke_root = build_dir / "hybrid_smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)

    scalar_dataset_config = smoke_root / "scalar_dataset.json"
    hybrid_dataset_config = smoke_root / "hybrid_dataset.json"
    hybrid_train_legacy_config = smoke_root / "hybrid_train_legacy.json"
    hybrid_train_enhanced_config = smoke_root / "hybrid_train_enhanced.json"
    hybrid_eval_config = smoke_root / "hybrid_eval_enhanced.json"
    hybrid_inverse_config = smoke_root / "hybrid_inverse_enhanced.json"

    scalar_dataset_config.write_text(
        json.dumps(
            {
                "dataset_name": "hybrid_smoke_scalar",
                "base_case_config": "examples/configs/case_b_dielectric_slab.json",
                "output_directory": "output/hybrid_smoke/scalar_dataset",
                "seed": 21,
                "num_designs": 4,
                "wavelengths": {"values": [0.78, 0.84]},
                "parameters": {
                    "thickness": {"min": 0.18, "max": 0.34},
                    "epsilon_real": {"min": 1.6, "max": 3.2},
                    "epsilon_imag": 0.0,
                },
                "split": {"train": 0.5, "val": 0.25, "test": 0.25},
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )
    hybrid_dataset_config.write_text(
        json.dumps(
            {
                "scalar_dataset_directory": "output/hybrid_smoke/scalar_dataset",
                "output_directory": "output/hybrid_smoke/hybrid_dataset",
                "crop": {"x_min": 0.18, "x_max": 1.62},
                "interface_exclusion_cells": 2,
                "edge_exclusion_cells": 1,
                "overwrite_output": True,
                "preview_design_ids": [],
            },
            indent=2,
        )
    )
    hybrid_train_legacy_config.write_text(
        json.dumps(
            {
                "dataset_directory": "output/hybrid_smoke/hybrid_dataset",
                "experiment_directory": "output/hybrid_smoke/hybrid_experiment_legacy",
                "seed": 21,
                "overwrite_output": True,
                "model": {
                    "latent_dim": 32,
                    "encoder_hidden_sizes": [32, 32],
                    "scalar_hidden_sizes": [32, 16],
                    "field_hidden_sizes": [48, 48],
                    "activation": "relu",
                    "dropout": 0.0,
                    "use_wave_features": True,
                },
                "training": {
                    "epochs": 40,
                    "batch_size": 4,
                    "learning_rate": 0.002,
                    "weight_decay": 1e-06,
                    "device": "cpu",
                    "early_stopping_patience": 12,
                },
                "losses": {
                    "scalar_weight": 1.0,
                    "field_weight": 1.0,
                    "physics_weight": 0.05,
                },
            },
            indent=2,
        )
    )
    hybrid_train_enhanced_config.write_text(
        json.dumps(
            {
                "dataset_directory": "output/hybrid_smoke/hybrid_dataset",
                "experiment_directory": "output/hybrid_smoke/hybrid_experiment_enhanced",
                "seed": 23,
                "overwrite_output": True,
                "model": {
                    "latent_dim": 32,
                    "encoder_hidden_sizes": [32, 32],
                    "scalar_hidden_sizes": [32, 16],
                    "field_hidden_sizes": [48, 48],
                    "activation": "relu",
                    "dropout": 0.0,
                    "use_wave_features": True,
                },
                "training": {
                    "epochs": 40,
                    "batch_size": 4,
                    "learning_rate": 0.002,
                    "weight_decay": 1e-06,
                    "device": "cpu",
                    "early_stopping_patience": 12,
                },
                "losses": {
                    "scalar_weight": 1.0,
                    "field_weight": 1.0,
                    "residual_loss_weight": 0.05,
                    "boundary_loss_weight": 0.01,
                    "source_loss_weight": 0.05,
                },
                "physics_regions": {
                    "boundary_region_width": 4,
                    "source_region_index": 10,
                },
            },
            indent=2,
        )
    )
    hybrid_eval_config.write_text(
        json.dumps(
            {
                "checkpoint_path": "output/hybrid_smoke/hybrid_experiment_enhanced/best_checkpoint.pt",
                "dataset_directory": "output/hybrid_smoke/hybrid_dataset",
                "output_directory": "output/hybrid_smoke/hybrid_eval_enhanced",
                "evaluate_splits": ["test"],
                "overwrite_output": True,
            },
            indent=2,
        )
    )
    hybrid_inverse_config.write_text(
        json.dumps(
            {
                "checkpoint_path": "output/hybrid_smoke/hybrid_experiment_enhanced/best_checkpoint.pt",
                "scalar_dataset_metadata_path": "output/hybrid_smoke/scalar_dataset/dataset_metadata.json",
                "output_directory": "output/hybrid_smoke/hybrid_inverse_enhanced",
                "objective": {
                    "wavelength": 0.84,
                    "targets": {
                        "normalized_transmission": 0.8,
                        "normalized_peak_intensity": 1.2,
                    },
                    "weights": {
                        "normalized_transmission": 1.0,
                        "normalized_peak_intensity": 0.25,
                    },
                },
                "search_grid": {
                    "thickness": {"min": 0.18, "max": 0.34, "count": 9},
                    "epsilon_real": {"min": 1.6, "max": 3.2, "count": 9},
                },
                "reevaluate_top_k": 2,
                "overwrite_output": True,
                "write_vtk": False,
            },
            indent=2,
        )
    )

    run_script(repo_root, "examples/ai/scripts/generate_dataset.py", "--config", str(scalar_dataset_config), "--build-dir", str(build_dir))
    run_script(repo_root, "examples/ai/scripts/prepare_hybrid_dataset.py", "--config", str(hybrid_dataset_config))

    hybrid_dataset = np.load(repo_root / "output/hybrid_smoke/hybrid_dataset/hybrid_dataset.npz")
    if not np.any(hybrid_dataset["physics_masks"]):
        raise AssertionError("Hybrid dataset did not produce any physics-mask points.")
    for name in ["background_masks", "source_side_masks", "transmission_side_masks"]:
        if name not in hybrid_dataset.files:
            raise AssertionError(f"Hybrid dataset is missing {name}.")
        if not np.any(hybrid_dataset[name]):
            raise AssertionError(f"Hybrid dataset {name} does not contain any true entries.")
    if not np.all(np.isfinite(hybrid_dataset["reference_residual_mean"])):
        raise AssertionError("Hybrid dataset residual statistics are not finite.")
    metadata = json.loads((repo_root / "output/hybrid_smoke/hybrid_dataset/dataset_metadata.json").read_text())
    for key in ["grid", "source", "absorber"]:
        if key not in metadata:
            raise AssertionError(f"Hybrid dataset metadata is missing {key}.")

    from ai.physics_losses.helmholtz import boundary_wave_loss, source_consistency_loss

    x_positions = np.linspace(0.0, 0.31, 32, dtype=np.float32)
    wavelength = np.asarray([0.8], dtype=np.float32)
    phase = (2.0 * np.pi / wavelength[0]) * x_positions
    forward_complex = np.exp(1j * phase)
    reflected_complex = np.exp(-1j * phase)
    forward_field = np.stack([np.real(forward_complex), np.imag(forward_complex)], axis=-1)[None, :, :]
    standing_field = np.stack(
        [np.real(forward_complex + 0.8 * reflected_complex), np.imag(forward_complex + 0.8 * reflected_complex)],
        axis=-1,
    )[None, :, :]
    boundary_mask = np.zeros((1, x_positions.shape[0]), dtype=bool)
    boundary_mask[:, -4:] = True
    source_mask = np.ones((1, x_positions.shape[0]), dtype=bool)
    source_mask[:, :2] = False
    background_epsilon = torch.as_tensor([1.0, 0.0], dtype=torch.float32)
    forward_boundary = boundary_wave_loss(
        predicted_field=torch.as_tensor(forward_field, dtype=torch.float32),
        wavelengths=torch.as_tensor(wavelength, dtype=torch.float32),
        boundary_mask=torch.as_tensor(boundary_mask, dtype=torch.bool),
        background_epsilon=background_epsilon,
        dx=float(x_positions[1] - x_positions[0]),
    )
    standing_boundary = boundary_wave_loss(
        predicted_field=torch.as_tensor(standing_field, dtype=torch.float32),
        wavelengths=torch.as_tensor(wavelength, dtype=torch.float32),
        boundary_mask=torch.as_tensor(boundary_mask, dtype=torch.bool),
        background_epsilon=background_epsilon,
        dx=float(x_positions[1] - x_positions[0]),
    )
    forward_source = source_consistency_loss(
        predicted_field=torch.as_tensor(forward_field, dtype=torch.float32),
        wavelengths=torch.as_tensor(wavelength, dtype=torch.float32),
        source_mask=torch.as_tensor(source_mask, dtype=torch.bool),
        x_positions=torch.as_tensor(x_positions, dtype=torch.float32),
        source_x_position=0.0,
        background_epsilon=background_epsilon,
        dx=float(x_positions[1] - x_positions[0]),
    )
    standing_source = source_consistency_loss(
        predicted_field=torch.as_tensor(standing_field, dtype=torch.float32),
        wavelengths=torch.as_tensor(wavelength, dtype=torch.float32),
        source_mask=torch.as_tensor(source_mask, dtype=torch.bool),
        x_positions=torch.as_tensor(x_positions, dtype=torch.float32),
        source_x_position=0.0,
        background_epsilon=background_epsilon,
        dx=float(x_positions[1] - x_positions[0]),
    )
    if not bool(torch.isfinite(forward_boundary).item()) or not bool(torch.isfinite(standing_boundary).item()):
        raise AssertionError("Boundary loss returned a non-finite value.")
    if not bool(torch.isfinite(forward_source).item()) or not bool(torch.isfinite(standing_source).item()):
        raise AssertionError("Source loss returned a non-finite value.")
    if float(standing_boundary) <= float(forward_boundary):
        raise AssertionError("Boundary loss did not increase for a reflected standing-wave field.")
    if float(standing_source) <= float(forward_source):
        raise AssertionError("Source loss did not increase for a reflected standing-wave field.")

    run_script(repo_root, "examples/ai/scripts/train_hybrid_model.py", "--config", str(hybrid_train_legacy_config))
    if not (repo_root / "output/hybrid_smoke/hybrid_experiment_legacy/best_checkpoint.pt").exists():
        raise AssertionError("Legacy hybrid training did not create a checkpoint.")

    run_script(repo_root, "examples/ai/scripts/train_hybrid_model.py", "--config", str(hybrid_train_enhanced_config))
    enhanced_checkpoint = repo_root / "output/hybrid_smoke/hybrid_experiment_enhanced/best_checkpoint.pt"
    if not enhanced_checkpoint.exists():
        raise AssertionError("Enhanced hybrid training did not create a checkpoint.")
    enhanced_summary = json.loads(
        (repo_root / "output/hybrid_smoke/hybrid_experiment_enhanced/training_summary.json").read_text()
    )
    if enhanced_summary["loss_weights"]["boundary_loss_weight"] <= 0.0:
        raise AssertionError("Enhanced hybrid summary did not record the boundary loss weight.")
    if enhanced_summary["loss_weights"]["source_loss_weight"] <= 0.0:
        raise AssertionError("Enhanced hybrid summary did not record the source loss weight.")
    if "predicted_boundary" not in enhanced_summary["split_summary"]["test"]:
        raise AssertionError("Enhanced hybrid summary is missing boundary statistics.")
    if "predicted_source" not in enhanced_summary["split_summary"]["test"]:
        raise AssertionError("Enhanced hybrid summary is missing source statistics.")

    run_script(repo_root, "examples/ai/scripts/evaluate_hybrid_model.py", "--config", str(hybrid_eval_config))
    metrics_path = repo_root / "output/hybrid_smoke/hybrid_eval_enhanced/metrics_test.json"
    if not metrics_path.exists():
        raise AssertionError("Hybrid evaluation metrics are missing.")
    metrics_payload = json.loads(metrics_path.read_text())
    for key in ["predicted_boundary", "reference_boundary", "predicted_source", "reference_source"]:
        if key not in metrics_payload:
            raise AssertionError(f"Enhanced evaluation metrics are missing {key}.")

    run_script(repo_root, "examples/ai/scripts/run_hybrid_inverse_design.py", "--config", str(hybrid_inverse_config), "--build-dir", str(build_dir))
    if not (repo_root / "output/hybrid_smoke/hybrid_inverse_enhanced/reevaluated_candidates.csv").exists():
        raise AssertionError("Hybrid inverse-design reevaluation output is missing.")


if __name__ == "__main__":
    main()
