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

from ai.datasets.tabular import (
    apply_design_limits_with_seed,
    fit_standard_scaler,
    load_tabular_dataset,
    parameter_domain_bounds,
)
from ai.models.mlp import MLPRegressor, build_hidden_sizes
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_json


@dataclass(frozen=True)
class TrainingConfig:
    dataset_directory: Path
    experiment_directory: Path
    seed: int
    overwrite_output: bool
    model: dict[str, Any]
    training: dict[str, Any]
    target_columns: list[str] | None
    data_subset: dict[str, int]
    data_subset_seed: int | None


def load_training_config(config_path: Path, repo_root: Path) -> TrainingConfig:
    payload = load_json(config_path)
    return TrainingConfig(
        dataset_directory=resolve_repo_path(repo_root, payload["dataset_directory"]),
        experiment_directory=resolve_repo_path(repo_root, payload["experiment_directory"]),
        seed=int(payload.get("seed", 0)),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        model=dict(payload.get("model", {})),
        training=dict(payload.get("training", {})),
        target_columns=(list(payload["target_columns"]) if payload.get("target_columns") else None),
        data_subset={key: int(value) for key, value in payload.get("data_subset", {}).items()},
        data_subset_seed=(int(payload["data_subset_seed"]) if payload.get("data_subset_seed") is not None else None),
    )

def train_from_config(config: TrainingConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.experiment_directory, overwrite=config.overwrite_output)
    set_global_seed(config.seed)

    dataset = load_tabular_dataset(config.dataset_directory, target_columns=config.target_columns)
    if config.data_subset:
        dataset = apply_design_limits_with_seed(
            dataset,
            config.data_subset,
            selection_seed=config.data_subset_seed,
        )
    feature_scaler = fit_standard_scaler(dataset.train.features)
    target_scaler = fit_standard_scaler(dataset.train.targets)

    train_features = feature_scaler.transform(dataset.train.features)
    train_targets = target_scaler.transform(dataset.train.targets)

    validation_split = dataset.val if dataset.val.features.shape[0] > 0 else dataset.train
    val_features = feature_scaler.transform(validation_split.features)
    val_targets = target_scaler.transform(validation_split.targets)

    model = MLPRegressor(
        input_dim=len(dataset.feature_columns),
        output_dim=len(dataset.target_columns),
        hidden_sizes=build_hidden_sizes(config.model),
        activation=str(config.model.get("activation", "relu")),
        dropout=float(config.model.get("dropout", 0.0)),
    )
    device = _resolve_device(str(config.training.get("device", "cpu")))
    model = model.to(device)

    train_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(train_features, dtype=torch.float32),
            torch.as_tensor(train_targets, dtype=torch.float32),
        ),
        batch_size=min(int(config.training.get("batch_size", 32)), max(len(train_features), 1)),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.training.get("learning_rate", 1.0e-3)),
        weight_decay=float(config.training.get("weight_decay", 0.0)),
    )
    loss_function = nn.MSELoss()

    epochs = int(config.training.get("epochs", 200))
    patience = int(config.training.get("early_stopping_patience", 40))
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history_rows: list[dict[str, float | int]] = []
    checkpoint_path = config.experiment_directory / "best_checkpoint.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        for batch_inputs, batch_targets in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            prediction = model(batch_inputs)
            loss = loss_function(prediction, batch_targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch_inputs.shape[0]
            sample_count += int(batch_inputs.shape[0])

        train_loss = running_loss / max(sample_count, 1)
        val_loss = _evaluate_loss(
            model=model,
            features=val_features,
            targets=val_targets,
            loss_function=loss_function,
            device=device,
        )
        history_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss - 1.0e-8:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            _save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                config=config,
                dataset=dataset,
                feature_scaler=feature_scaler,
                target_scaler=target_scaler,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    split_metrics: dict[str, Any] = {}
    for split_name, split_data in dataset.splits.items():
        if split_data.features.shape[0] == 0:
            continue
        prediction = _predict_array(
            model=model,
            features=split_data.features,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            device=device,
        )
        split_metrics[split_name] = compute_regression_metrics(
            reference=split_data.targets,
            prediction=prediction,
            target_columns=dataset.target_columns,
        )

    _write_history_csv(config.experiment_directory / "history.csv", history_rows)
    _write_training_curve(config.experiment_directory / "training_curve.png", history_rows)

    summary = {
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "experiment_directory": _relative_to_repo(config.experiment_directory, repo_root),
        "checkpoint_path": _relative_to_repo(checkpoint_path, repo_root),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "device": device,
        "split_metrics": split_metrics,
    }
    write_json(config.experiment_directory / "training_summary.json", summary)
    write_json(config.experiment_directory / "training_config_used.json", _config_to_dict(config, repo_root))
    return summary

def compute_regression_metrics(
    *,
    reference: np.ndarray,
    prediction: np.ndarray,
    target_columns: list[str],
) -> dict[str, Any]:
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction arrays must have the same shape.")

    metrics: dict[str, Any] = {"overall": {}, "per_target": {}}
    mae_values: list[float] = []
    rmse_values: list[float] = []
    rel_values: list[float] = []

    for index, target in enumerate(target_columns):
        errors = prediction[:, index] - reference[:, index]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors**2)))
        relative_error = float(
            np.mean(np.abs(errors) / np.maximum(np.abs(reference[:, index]), 1.0e-8))
        )
        metrics["per_target"][target] = {
            "mae": mae,
            "rmse": rmse,
            "mean_relative_error": relative_error,
        }
        mae_values.append(mae)
        rmse_values.append(rmse)
        rel_values.append(relative_error)

    metrics["overall"] = {
        "mean_mae": float(np.mean(mae_values)),
        "mean_rmse": float(np.mean(rmse_values)),
        "mean_relative_error": float(np.mean(rel_values)),
    }
    return metrics


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _save_checkpoint(
    *,
    checkpoint_path: Path,
    model: MLPRegressor,
    config: TrainingConfig,
    dataset: Any,
    feature_scaler: Any,
    target_scaler: Any,
) -> None:
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": config.model,
        "feature_columns": dataset.feature_columns,
        "target_columns": dataset.target_columns,
        "input_dim": len(dataset.feature_columns),
        "output_dim": len(dataset.target_columns),
        "feature_scaler": feature_scaler.to_dict(),
        "target_scaler": target_scaler.to_dict(),
        "feature_domain": parameter_domain_bounds(dataset.metadata, dataset.feature_columns),
        "dataset_metadata": dataset.metadata,
    }
    torch.save(checkpoint, checkpoint_path)


def _predict_array(
    *,
    model: MLPRegressor,
    features: np.ndarray,
    feature_scaler: Any,
    target_scaler: Any,
    device: str,
) -> np.ndarray:
    normalized = feature_scaler.transform(features)
    with torch.no_grad():
        inputs = torch.as_tensor(normalized, dtype=torch.float32, device=device)
        prediction = model(inputs).cpu().numpy()
    return target_scaler.inverse_transform(prediction)


def _evaluate_loss(
    *,
    model: MLPRegressor,
    features: np.ndarray,
    targets: np.ndarray,
    loss_function: nn.Module,
    device: str,
) -> float:
    model.eval()
    with torch.no_grad():
        inputs = torch.as_tensor(features, dtype=torch.float32, device=device)
        labels = torch.as_tensor(targets, dtype=torch.float32, device=device)
        prediction = model(inputs)
        return float(loss_function(prediction, labels).item())


def _resolve_device(requested_device: str) -> str:
    if requested_device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _write_history_csv(path: Path, history_rows: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history_rows)


def _write_training_curve(path: Path, history_rows: list[dict[str, float | int]]) -> None:
    if not history_rows:
        return
    epochs = [int(row["epoch"]) for row in history_rows]
    train_loss = [float(row["train_loss"]) for row in history_rows]
    val_loss = [float(row["val_loss"]) for row in history_rows]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(epochs, train_loss, label="train")
    ax.plot(epochs, val_loss, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Neon Surrogate Training Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _config_to_dict(config: TrainingConfig, repo_root: Path) -> dict[str, Any]:
    return {
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "experiment_directory": _relative_to_repo(config.experiment_directory, repo_root),
        "seed": config.seed,
        "overwrite_output": config.overwrite_output,
        "model": config.model,
        "training": config.training,
        "target_columns": config.target_columns,
        "data_subset": config.data_subset,
        "data_subset_seed": config.data_subset_seed,
    }


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()