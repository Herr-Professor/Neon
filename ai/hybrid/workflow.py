from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.datasets.tabular import StandardScaler, fit_standard_scaler, parameter_domain_bounds
from ai.field_models.centerline import HybridCenterlineNet
from ai.hybrid.dataset import (
    apply_design_limits_with_seed,
    build_boundary_region_mask,
    build_source_region_mask,
    load_hybrid_dataset,
    source_x_position,
)
from ai.operators.helmholtz_1d import discrete_centerline_residual_numpy, residual_statistics_numpy
from ai.physics_losses.helmholtz import (
    boundary_wave_loss,
    boundary_wave_statistics_numpy,
    helmholtz_residual_loss,
    source_consistency_loss,
    source_consistency_statistics_numpy,
)
from ai.training.workflow import compute_regression_metrics
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_json


@dataclass(frozen=True)
class HybridTrainingConfig:
    dataset_directory: Path
    experiment_directory: Path
    seed: int
    overwrite_output: bool
    model: dict[str, Any]
    training: dict[str, Any]
    losses: dict[str, Any]
    physics_regions: dict[str, Any]
    data_subset: dict[str, int]
    data_subset_seed: int | None


def load_hybrid_training_config(config_path: Path, repo_root: Path) -> HybridTrainingConfig:
    payload = load_json(config_path)
    return HybridTrainingConfig(
        dataset_directory=resolve_repo_path(repo_root, payload["dataset_directory"]),
        experiment_directory=resolve_repo_path(repo_root, payload["experiment_directory"]),
        seed=int(payload.get("seed", 0)),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        model=dict(payload.get("model", {})),
        training=dict(payload.get("training", {})),
        losses=dict(payload.get("losses", {})),
        physics_regions=dict(payload.get("physics_regions", {})),
        data_subset={key: int(value) for key, value in payload.get("data_subset", {}).items()},
        data_subset_seed=(int(payload["data_subset_seed"]) if payload.get("data_subset_seed") is not None else None),
    )


def train_hybrid_from_config(config: HybridTrainingConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.experiment_directory, overwrite=config.overwrite_output)
    set_global_seed(config.seed)

    dataset = load_hybrid_dataset(config.dataset_directory)
    if config.data_subset:
        dataset = apply_design_limits_with_seed(
            dataset,
            config.data_subset,
            selection_seed=config.data_subset_seed,
        )

    feature_scaler = fit_standard_scaler(dataset.train.features)
    scalar_target_scaler = fit_standard_scaler(dataset.train.scalar_targets)
    field_scaler = _fit_field_scaler(dataset.train.field_targets)

    train_loader = _build_loader(
        split=dataset.train,
        feature_scaler=feature_scaler,
        scalar_target_scaler=scalar_target_scaler,
        field_scaler=field_scaler,
        dataset=dataset,
        boundary_region_width=_boundary_region_width(config, dataset),
        source_x_position_value=_source_x_position(config, dataset),
        batch_size=min(int(config.training.get("batch_size", 16)), max(dataset.train.features.shape[0], 1)),
    )
    validation_split = dataset.val if dataset.val.features.shape[0] > 0 else dataset.train

    model = HybridCenterlineNet(
        feature_dim=len(dataset.feature_columns),
        scalar_output_dim=len(dataset.scalar_target_columns),
        latent_dim=int(config.model.get("latent_dim", 48)),
        encoder_hidden_sizes=[int(value) for value in config.model.get("encoder_hidden_sizes", [64, 64])],
        scalar_hidden_sizes=[int(value) for value in config.model.get("scalar_hidden_sizes", [64, 32])],
        field_hidden_sizes=[int(value) for value in config.model.get("field_hidden_sizes", [96, 96])],
        wavelength_index=dataset.feature_columns.index("wavelength"),
        x_min=float(dataset.x_positions[0]),
        x_max=float(dataset.x_positions[-1]),
        activation=str(config.model.get("activation", "relu")),
        dropout=float(config.model.get("dropout", 0.0)),
        use_wave_features=bool(config.model.get("use_wave_features", True)),
    )
    device = _resolve_device(str(config.training.get("device", "cpu")))
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.training.get("learning_rate", 1.0e-3)),
        weight_decay=float(config.training.get("weight_decay", 0.0)),
    )
    mse_loss = nn.MSELoss()
    scalar_weight = float(config.losses.get("scalar_weight", 1.0))
    field_weight = float(config.losses.get("field_weight", 1.0))
    residual_weight = _residual_loss_weight(config.losses)
    boundary_weight = float(config.losses.get("boundary_loss_weight", 0.0))
    source_weight = float(config.losses.get("source_loss_weight", 0.0))

    field_scaler_mean = torch.as_tensor(field_scaler.mean, dtype=torch.float32, device=device).view(1, 1, -1)
    field_scaler_scale = torch.as_tensor(field_scaler.scale, dtype=torch.float32, device=device).view(1, 1, -1)
    x_positions = torch.as_tensor(dataset.x_positions, dtype=torch.float32, device=device)
    background_epsilon = torch.as_tensor(
        [
            float(dataset.metadata["background_permittivity"]["real"]),
            float(dataset.metadata["background_permittivity"]["imag"]),
        ],
        dtype=torch.float32,
        device=device,
    )
    source_x_position_value = _source_x_position(config, dataset)

    epochs = int(config.training.get("epochs", 120))
    patience = int(config.training.get("early_stopping_patience", 25))
    best_val_total = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history_rows: list[dict[str, float | int]] = []
    checkpoint_path = config.experiment_directory / "best_checkpoint.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_components = {"total": 0.0, "scalar": 0.0, "field": 0.0, "residual": 0.0, "boundary": 0.0, "source": 0.0}
        sample_count = 0

        for batch in train_loader:
            features_norm, raw_features, scalar_targets_norm, field_targets_norm, epsilon_profile, physics_mask, boundary_mask, source_mask = [
                item.to(device) for item in batch
            ]
            wavelengths = raw_features[:, dataset.feature_columns.index("wavelength")]
            optimizer.zero_grad()
            prediction = model(
                normalized_features=features_norm,
                raw_features=raw_features,
                x_positions=x_positions,
                epsilon_profile=epsilon_profile,
            )
            scalar_loss = mse_loss(prediction["scalar"], scalar_targets_norm)
            field_loss = mse_loss(prediction["field"], field_targets_norm)
            predicted_field_physical = prediction["field"] * field_scaler_scale + field_scaler_mean
            residual_loss = helmholtz_residual_loss(
                predicted_field=predicted_field_physical,
                epsilon_profile=epsilon_profile,
                wavelengths=wavelengths,
                physics_mask=physics_mask,
                dx=dataset.dx,
            )
            boundary_loss = boundary_wave_loss(
                predicted_field=predicted_field_physical,
                wavelengths=wavelengths,
                boundary_mask=boundary_mask,
                background_epsilon=background_epsilon,
                dx=dataset.dx,
            )
            source_loss = source_consistency_loss(
                predicted_field=predicted_field_physical,
                wavelengths=wavelengths,
                source_mask=source_mask,
                x_positions=x_positions,
                source_x_position=source_x_position_value,
                background_epsilon=background_epsilon,
                dx=dataset.dx,
            )
            total_loss = (
                scalar_weight * scalar_loss
                + field_weight * field_loss
                + residual_weight * residual_loss
                + boundary_weight * boundary_loss
                + source_weight * source_loss
            )
            total_loss.backward()
            optimizer.step()

            batch_size = int(features_norm.shape[0])
            train_components["total"] += float(total_loss.item()) * batch_size
            train_components["scalar"] += float(scalar_loss.item()) * batch_size
            train_components["field"] += float(field_loss.item()) * batch_size
            train_components["residual"] += float(residual_loss.item()) * batch_size
            train_components["boundary"] += float(boundary_loss.item()) * batch_size
            train_components["source"] += float(source_loss.item()) * batch_size
            sample_count += batch_size

        train_components = {key: value / max(sample_count, 1) for key, value in train_components.items()}
        val_components = _evaluate_components(
            model=model,
            split=validation_split,
            dataset=dataset,
            feature_scaler=feature_scaler,
            scalar_target_scaler=scalar_target_scaler,
            field_scaler=field_scaler,
            scalar_weight=scalar_weight,
            field_weight=field_weight,
            residual_weight=residual_weight,
            boundary_weight=boundary_weight,
            source_weight=source_weight,
            boundary_region_width=_boundary_region_width(config, dataset),
            source_x_position_value=source_x_position_value,
            device=device,
        )
        history_rows.append(
            {
                "epoch": epoch,
                "train_total": train_components["total"],
                "train_scalar": train_components["scalar"],
                "train_field": train_components["field"],
                "train_residual": train_components["residual"],
                "train_boundary": train_components["boundary"],
                "train_source": train_components["source"],
                "val_total": val_components["total"],
                "val_scalar": val_components["scalar"],
                "val_field": val_components["field"],
                "val_residual": val_components["residual"],
                "val_boundary": val_components["boundary"],
                "val_source": val_components["source"],
            }
        )

        if val_components["total"] < best_val_total - 1.0e-8:
            best_val_total = val_components["total"]
            best_epoch = epoch
            stale_epochs = 0
            _save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                config=config,
                dataset=dataset,
                feature_scaler=feature_scaler,
                scalar_target_scaler=scalar_target_scaler,
                field_scaler=field_scaler,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    split_summary: dict[str, Any] = {}
    for split_name, split in dataset.splits.items():
        if split.features.shape[0] == 0:
            continue
        scalar_prediction, field_prediction = _predict_split(
            model=model,
            split=split,
            dataset=dataset,
            feature_scaler=feature_scaler,
            scalar_target_scaler=scalar_target_scaler,
            field_scaler=field_scaler,
            device=device,
        )
        split_summary[split_name] = {
            "scalar_metrics": compute_regression_metrics(
                reference=split.scalar_targets,
                prediction=scalar_prediction,
                target_columns=dataset.scalar_target_columns,
            ),
            "field_metrics": _compute_field_metrics(
                reference=split.field_targets,
                prediction=field_prediction,
            ),
            "predicted_residual": _compute_residual_summary(
                field_prediction,
                split.epsilon_profile,
                split.features[:, dataset.feature_columns.index("wavelength")],
                split.physics_mask,
                dataset.dx,
            ),
            "predicted_boundary": _compute_boundary_summary(
                field_prediction=field_prediction,
                split=split,
                dataset=dataset,
                boundary_region_width=_boundary_region_width(config, dataset),
            ),
            "predicted_source": _compute_source_summary(
                field_prediction=field_prediction,
                split=split,
                dataset=dataset,
                boundary_region_width=_boundary_region_width(config, dataset),
                source_x_position_value=source_x_position_value,
            ),
            "reference_residual": {
                "mean": float(np.mean(split.reference_residual_mean)),
                "max": float(np.max(split.reference_residual_max)),
            },
            "reference_boundary": _compute_boundary_summary(
                field_prediction=split.field_targets,
                split=split,
                dataset=dataset,
                boundary_region_width=_boundary_region_width(config, dataset),
            ),
            "reference_source": _compute_source_summary(
                field_prediction=split.field_targets,
                split=split,
                dataset=dataset,
                boundary_region_width=_boundary_region_width(config, dataset),
                source_x_position_value=source_x_position_value,
            ),
        }

    _write_history_csv(config.experiment_directory / "history.csv", history_rows)
    _write_training_curve(config.experiment_directory / "loss_curve.png", history_rows)

    summary = {
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "experiment_directory": _relative_to_repo(config.experiment_directory, repo_root),
        "checkpoint_path": _relative_to_repo(checkpoint_path, repo_root),
        "best_epoch": best_epoch,
        "best_val_total": best_val_total,
        "device": device,
        "loss_weights": {
            "scalar_weight": scalar_weight,
            "field_weight": field_weight,
            "residual_loss_weight": residual_weight,
            "boundary_loss_weight": boundary_weight,
            "source_loss_weight": source_weight,
        },
        "physics_regions": {
            "boundary_region_width": _boundary_region_width(config, dataset),
            "source_region_index": _source_region_index(config, dataset),
            "source_x_position": source_x_position_value,
        },
        "split_summary": split_summary,
    }
    write_json(config.experiment_directory / "training_summary.json", summary)
    write_json(config.experiment_directory / "training_config_used.json", _config_to_dict(config, repo_root))
    return summary


def _fit_field_scaler(field_targets: np.ndarray) -> StandardScaler:
    flattened = field_targets.reshape(-1, field_targets.shape[-1])
    return fit_standard_scaler(flattened)


def _build_loader(
    *,
    split: Any,
    feature_scaler: StandardScaler,
    scalar_target_scaler: StandardScaler,
    field_scaler: StandardScaler,
    dataset: Any,
    boundary_region_width: int,
    source_x_position_value: float,
    batch_size: int,
) -> DataLoader:
    features_norm = feature_scaler.transform(split.features)
    scalar_targets_norm = scalar_target_scaler.transform(split.scalar_targets)
    field_targets_norm = field_scaler.transform(split.field_targets.reshape(-1, split.field_targets.shape[-1])).reshape(
        split.field_targets.shape
    )
    boundary_mask = build_boundary_region_mask(split=split, boundary_region_width=boundary_region_width)
    source_mask = build_source_region_mask(
        split=split,
        positions=dataset.x_positions,
        source_x_position_value=source_x_position_value,
        boundary_region_width=boundary_region_width,
    )
    dataset = TensorDataset(
        torch.as_tensor(features_norm, dtype=torch.float32),
        torch.as_tensor(split.features, dtype=torch.float32),
        torch.as_tensor(scalar_targets_norm, dtype=torch.float32),
        torch.as_tensor(field_targets_norm, dtype=torch.float32),
        torch.as_tensor(split.epsilon_profile, dtype=torch.float32),
        torch.as_tensor(split.physics_mask, dtype=torch.bool),
        torch.as_tensor(boundary_mask, dtype=torch.bool),
        torch.as_tensor(source_mask, dtype=torch.bool),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def _evaluate_components(
    *,
    model: HybridCenterlineNet,
    split: Any,
    dataset: Any,
    feature_scaler: StandardScaler,
    scalar_target_scaler: StandardScaler,
    field_scaler: StandardScaler,
    scalar_weight: float,
    field_weight: float,
    residual_weight: float,
    boundary_weight: float,
    source_weight: float,
    boundary_region_width: int,
    source_x_position_value: float,
    device: str,
) -> dict[str, float]:
    if split.features.shape[0] == 0:
        return {"total": 0.0, "scalar": 0.0, "field": 0.0, "residual": 0.0, "boundary": 0.0, "source": 0.0}

    mse_loss = nn.MSELoss()
    field_scaler_mean = torch.as_tensor(field_scaler.mean, dtype=torch.float32, device=device).view(1, 1, -1)
    field_scaler_scale = torch.as_tensor(field_scaler.scale, dtype=torch.float32, device=device).view(1, 1, -1)
    features_norm = torch.as_tensor(feature_scaler.transform(split.features), dtype=torch.float32, device=device)
    raw_features = torch.as_tensor(split.features, dtype=torch.float32, device=device)
    scalar_targets_norm = torch.as_tensor(
        scalar_target_scaler.transform(split.scalar_targets),
        dtype=torch.float32,
        device=device,
    )
    field_targets_norm = torch.as_tensor(
        field_scaler.transform(split.field_targets.reshape(-1, split.field_targets.shape[-1])).reshape(split.field_targets.shape),
        dtype=torch.float32,
        device=device,
    )
    epsilon_profile = torch.as_tensor(split.epsilon_profile, dtype=torch.float32, device=device)
    physics_mask = torch.as_tensor(split.physics_mask, dtype=torch.bool, device=device)
    boundary_mask = torch.as_tensor(
        build_boundary_region_mask(split=split, boundary_region_width=boundary_region_width),
        dtype=torch.bool,
        device=device,
    )
    source_mask = torch.as_tensor(
        build_source_region_mask(
            split=split,
            positions=dataset.x_positions,
            source_x_position_value=source_x_position_value,
            boundary_region_width=boundary_region_width,
        ),
        dtype=torch.bool,
        device=device,
    )
    wavelengths = raw_features[:, dataset.feature_columns.index("wavelength")]
    x_positions = torch.as_tensor(dataset.x_positions, dtype=torch.float32, device=device)
    background_epsilon = torch.as_tensor(
        [
            float(dataset.metadata["background_permittivity"]["real"]),
            float(dataset.metadata["background_permittivity"]["imag"]),
        ],
        dtype=torch.float32,
        device=device,
    )

    model.eval()
    with torch.no_grad():
        prediction = model(
            normalized_features=features_norm,
            raw_features=raw_features,
            x_positions=x_positions,
            epsilon_profile=epsilon_profile,
        )
        scalar_loss = mse_loss(prediction["scalar"], scalar_targets_norm)
        field_loss = mse_loss(prediction["field"], field_targets_norm)
        predicted_field_physical = prediction["field"] * field_scaler_scale + field_scaler_mean
        residual_loss = helmholtz_residual_loss(
            predicted_field=predicted_field_physical,
            epsilon_profile=epsilon_profile,
            wavelengths=wavelengths,
            physics_mask=physics_mask,
            dx=dataset.dx,
        )
        boundary_loss = boundary_wave_loss(
            predicted_field=predicted_field_physical,
            wavelengths=wavelengths,
            boundary_mask=boundary_mask,
            background_epsilon=background_epsilon,
            dx=dataset.dx,
        )
        source_loss = source_consistency_loss(
            predicted_field=predicted_field_physical,
            wavelengths=wavelengths,
            source_mask=source_mask,
            x_positions=x_positions,
            source_x_position=source_x_position_value,
            background_epsilon=background_epsilon,
            dx=dataset.dx,
        )
        total_loss = (
            scalar_weight * scalar_loss
            + field_weight * field_loss
            + residual_weight * residual_loss
            + boundary_weight * boundary_loss
            + source_weight * source_loss
        )

    return {
        "total": float(total_loss.item()),
        "scalar": float(scalar_loss.item()),
        "field": float(field_loss.item()),
        "residual": float(residual_loss.item()),
        "boundary": float(boundary_loss.item()),
        "source": float(source_loss.item()),
    }


def _predict_split(
    *,
    model: HybridCenterlineNet,
    split: Any,
    dataset: Any,
    feature_scaler: StandardScaler,
    scalar_target_scaler: StandardScaler,
    field_scaler: StandardScaler,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    features_norm = torch.as_tensor(feature_scaler.transform(split.features), dtype=torch.float32, device=device)
    raw_features = torch.as_tensor(split.features, dtype=torch.float32, device=device)
    epsilon_profile = torch.as_tensor(split.epsilon_profile, dtype=torch.float32, device=device)
    x_positions = torch.as_tensor(dataset.x_positions, dtype=torch.float32, device=device)
    with torch.no_grad():
        prediction = model(
            normalized_features=features_norm,
            raw_features=raw_features,
            x_positions=x_positions,
            epsilon_profile=epsilon_profile,
        )
    scalar_prediction = scalar_target_scaler.inverse_transform(prediction["scalar"].cpu().numpy())
    field_prediction = field_scaler.inverse_transform(prediction["field"].cpu().numpy())
    return scalar_prediction, field_prediction


def _compute_field_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    complex_error = np.sqrt(np.sum((prediction - reference) ** 2, axis=-1))
    reference_intensity = np.sum(reference**2, axis=-1)
    prediction_intensity = np.sum(prediction**2, axis=-1)
    intensity_error = prediction_intensity - reference_intensity
    return {
        "mean_complex_mae": float(np.mean(np.abs(complex_error))),
        "mean_complex_rmse": float(np.sqrt(np.mean(complex_error**2))),
        "mean_intensity_mae": float(np.mean(np.abs(intensity_error))),
        "mean_intensity_rmse": float(np.sqrt(np.mean(intensity_error**2))),
    }


def _compute_residual_summary(
    field_prediction: np.ndarray,
    epsilon_profile: np.ndarray,
    wavelengths: np.ndarray,
    physics_mask: np.ndarray,
    dx: float,
) -> dict[str, float]:
    residual = discrete_centerline_residual_numpy(field_prediction, epsilon_profile, wavelengths, dx)
    stats = residual_statistics_numpy(residual, physics_mask)
    return {"mean": float(stats["global_mean"]), "max": float(stats["global_max"])}


def _compute_boundary_summary(
    *,
    field_prediction: np.ndarray,
    split: Any,
    dataset: Any,
    boundary_region_width: int,
) -> dict[str, float]:
    boundary_mask = build_boundary_region_mask(split=split, boundary_region_width=boundary_region_width)
    stats = boundary_wave_statistics_numpy(
        field=field_prediction,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        boundary_mask=boundary_mask,
        background_epsilon=np.asarray(
            [
                float(dataset.metadata["background_permittivity"]["real"]),
                float(dataset.metadata["background_permittivity"]["imag"]),
            ],
            dtype=np.float64,
        ),
        dx=dataset.dx,
    )
    return {"mean": float(stats["global_mean"]), "max": float(stats["global_max"])}


def _compute_source_summary(
    *,
    field_prediction: np.ndarray,
    split: Any,
    dataset: Any,
    boundary_region_width: int,
    source_x_position_value: float,
) -> dict[str, float]:
    source_mask = build_source_region_mask(
        split=split,
        positions=dataset.x_positions,
        source_x_position_value=source_x_position_value,
        boundary_region_width=boundary_region_width,
    )
    stats = source_consistency_statistics_numpy(
        field=field_prediction,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        source_mask=source_mask,
        x_positions=dataset.x_positions,
        source_x_position=source_x_position_value,
        background_epsilon=np.asarray(
            [
                float(dataset.metadata["background_permittivity"]["real"]),
                float(dataset.metadata["background_permittivity"]["imag"]),
            ],
            dtype=np.float64,
        ),
        dx=dataset.dx,
    )
    return {"mean": float(stats["global_mean"]), "max": float(stats["global_max"])}


def _save_checkpoint(
    *,
    checkpoint_path: Path,
    model: HybridCenterlineNet,
    config: HybridTrainingConfig,
    dataset: Any,
    feature_scaler: StandardScaler,
    scalar_target_scaler: StandardScaler,
    field_scaler: StandardScaler,
) -> None:
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": config.model,
        "losses": config.losses,
        "physics_regions": config.physics_regions,
        "feature_columns": dataset.feature_columns,
        "scalar_target_columns": dataset.scalar_target_columns,
        "input_dim": len(dataset.feature_columns),
        "scalar_output_dim": len(dataset.scalar_target_columns),
        "wavelength_index": dataset.feature_columns.index("wavelength"),
        "feature_scaler": feature_scaler.to_dict(),
        "scalar_target_scaler": scalar_target_scaler.to_dict(),
        "field_scaler": field_scaler.to_dict(),
        "feature_domain": parameter_domain_bounds(dataset.metadata, dataset.feature_columns),
        "x_positions": dataset.x_positions.tolist(),
        "background_epsilon": [
            float(dataset.metadata["background_permittivity"]["real"]),
            float(dataset.metadata["background_permittivity"]["imag"]),
        ],
        "slab_center_x": float(dataset.metadata["slab_center_x"]),
    }
    torch.save(checkpoint, checkpoint_path)


def _write_history_csv(path: Path, history_rows: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_total",
                "train_scalar",
                "train_field",
                "train_residual",
                "train_boundary",
                "train_source",
                "val_total",
                "val_scalar",
                "val_field",
                "val_residual",
                "val_boundary",
                "val_source",
            ],
        )
        writer.writeheader()
        writer.writerows(history_rows)


def _write_training_curve(path: Path, history_rows: list[dict[str, float | int]]) -> None:
    if not history_rows:
        return
    epochs = [int(row["epoch"]) for row in history_rows]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.5), sharex=True)
    axes[0].plot(epochs, [float(row["train_total"]) for row in history_rows], label="train total")
    axes[0].plot(epochs, [float(row["val_total"]) for row in history_rows], label="val total")
    axes[0].set_ylabel("Total loss")
    axes[0].legend()

    axes[1].plot(epochs, [float(row["train_scalar"]) for row in history_rows], label="train scalar")
    axes[1].plot(epochs, [float(row["train_field"]) for row in history_rows], label="train field")
    axes[1].plot(epochs, [float(row["train_residual"]) for row in history_rows], label="train residual")
    axes[1].plot(epochs, [float(row["train_boundary"]) for row in history_rows], label="train boundary")
    axes[1].plot(epochs, [float(row["train_source"]) for row in history_rows], label="train source")
    axes[1].plot(epochs, [float(row["val_scalar"]) for row in history_rows], "--", label="val scalar")
    axes[1].plot(epochs, [float(row["val_field"]) for row in history_rows], "--", label="val field")
    axes[1].plot(epochs, [float(row["val_residual"]) for row in history_rows], "--", label="val residual")
    axes[1].plot(epochs, [float(row["val_boundary"]) for row in history_rows], "--", label="val boundary")
    axes[1].plot(epochs, [float(row["val_source"]) for row in history_rows], "--", label="val source")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Component loss")
    axes[1].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _resolve_device(requested_device: str) -> str:
    if requested_device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _config_to_dict(config: HybridTrainingConfig, repo_root: Path) -> dict[str, Any]:
    return {
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "experiment_directory": _relative_to_repo(config.experiment_directory, repo_root),
        "seed": config.seed,
        "overwrite_output": config.overwrite_output,
        "model": config.model,
        "training": config.training,
        "losses": config.losses,
        "physics_regions": config.physics_regions,
        "data_subset": config.data_subset,
        "data_subset_seed": config.data_subset_seed,
    }


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _residual_loss_weight(losses: dict[str, Any]) -> float:
    if "residual_loss_weight" in losses:
        return float(losses["residual_loss_weight"])
    return float(losses.get("physics_weight", 1.0e-3))


def _boundary_region_width(config: HybridTrainingConfig, dataset: Any) -> int:
    if "boundary_region_width" in config.physics_regions:
        return int(config.physics_regions["boundary_region_width"])
    if "boundary_region_width" in config.losses:
        return int(config.losses["boundary_region_width"])
    return int(dataset.metadata.get("edge_exclusion_cells", 1))


def _source_region_index(config: HybridTrainingConfig, dataset: Any) -> int:
    if "source_region_index" in config.physics_regions:
        return int(config.physics_regions["source_region_index"])
    if "source_region_index" in config.losses:
        return int(config.losses["source_region_index"])
    return int(dataset.metadata["source"]["x_index"])


def _source_x_position(config: HybridTrainingConfig, dataset: Any) -> float:
    return source_x_position(dataset.metadata, _source_region_index(config, dataset))
