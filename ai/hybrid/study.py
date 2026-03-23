from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.datasets.tabular import apply_design_limits_with_seed as apply_tabular_design_limits_with_seed
from ai.datasets.tabular import load_tabular_dataset
from ai.hybrid.dataset import (
    HybridSplit,
    apply_design_limits_with_seed as apply_hybrid_design_limits_with_seed,
    build_boundary_region_mask,
    build_source_region_mask,
    load_hybrid_dataset,
    source_x_position,
)
from ai.hybrid.inference import HybridPredictor
from ai.hybrid.workflow import HybridTrainingConfig, load_hybrid_training_config, train_hybrid_from_config
from ai.inference.surrogate import SurrogatePredictor
from ai.physics_losses.helmholtz import boundary_wave_statistics_numpy, source_consistency_statistics_numpy
from ai.training.workflow import TrainingConfig, compute_regression_metrics, load_training_config, train_from_config
from ai.utils import ensure_directory, load_json, read_csv_rows, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class EnhancedHybridStudyConfig:
    baseline_training_config: Path
    hybrid_training_config: Path
    enhanced_training_config: Path
    baseline_ood_dataset_directory: Path | None
    hybrid_ood_dataset_directory: Path | None
    output_directory: Path
    overwrite_output: bool
    train_design_counts: list[int]
    subset_seeds: list[int]
    boundary_loss_weights: list[float]
    source_loss_weights: list[float]


def load_enhanced_hybrid_study_config(config_path: Path, repo_root: Path) -> EnhancedHybridStudyConfig:
    payload = load_json(config_path)
    return EnhancedHybridStudyConfig(
        baseline_training_config=resolve_repo_path(repo_root, payload["baseline_training_config"]),
        hybrid_training_config=resolve_repo_path(repo_root, payload["hybrid_training_config"]),
        enhanced_training_config=resolve_repo_path(repo_root, payload["enhanced_training_config"]),
        baseline_ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["baseline_ood_dataset_directory"])
            if payload.get("baseline_ood_dataset_directory")
            else None
        ),
        hybrid_ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["hybrid_ood_dataset_directory"])
            if payload.get("hybrid_ood_dataset_directory")
            else None
        ),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        train_design_counts=[int(value) for value in payload["train_design_counts"]],
        subset_seeds=[int(value) for value in payload["subset_seeds"]],
        boundary_loss_weights=[float(value) for value in payload["boundary_loss_weights"]],
        source_loss_weights=[float(value) for value in payload["source_loss_weights"]],
    )


def run_enhanced_hybrid_study(config: EnhancedHybridStudyConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)

    baseline_base_config = load_training_config(config.baseline_training_config, repo_root)
    hybrid_base_config = load_hybrid_training_config(config.hybrid_training_config, repo_root)
    enhanced_base_config = load_hybrid_training_config(config.enhanced_training_config, repo_root)

    baseline_dataset = load_tabular_dataset(baseline_base_config.dataset_directory)
    hybrid_dataset = load_hybrid_dataset(hybrid_base_config.dataset_directory)
    enhanced_dataset = load_hybrid_dataset(enhanced_base_config.dataset_directory)
    _validate_train_design_counts(config.train_design_counts, baseline_dataset, hybrid_dataset, enhanced_dataset)

    baseline_ood = _load_ood_tabular(config.baseline_ood_dataset_directory) if config.baseline_ood_dataset_directory else None
    hybrid_ood = _load_ood_hybrid(config.hybrid_ood_dataset_directory) if config.hybrid_ood_dataset_directory else None

    full_rows: list[dict[str, Any]] = []
    full_root = config.output_directory / "full_models"
    ensure_directory(full_root)

    baseline_full = _train_baseline_variant(
        label="model_a_baseline",
        config=baseline_base_config,
        repo_root=repo_root,
        experiment_directory=full_root / "model_a_baseline",
        ood_payload=baseline_ood,
    )
    full_rows.append(baseline_full)

    hybrid_full = _train_hybrid_variant(
        label="model_b_current",
        config=hybrid_base_config,
        repo_root=repo_root,
        experiment_directory=full_root / "model_b_current",
        ood_payload=hybrid_ood,
    )
    full_rows.append(hybrid_full)

    enhanced_full = _train_hybrid_variant(
        label="model_c_enhanced",
        config=enhanced_base_config,
        repo_root=repo_root,
        experiment_directory=full_root / "model_c_enhanced",
        ood_payload=hybrid_ood,
    )
    full_rows.append(enhanced_full)

    full_rows.append(
        _train_hybrid_variant(
            label="model_c_no_boundary",
            config=_with_loss_overrides(
                enhanced_base_config,
                {
                    "boundary_loss_weight": 0.0,
                },
            ),
            repo_root=repo_root,
            experiment_directory=full_root / "model_c_no_boundary",
            ood_payload=hybrid_ood,
        )
    )
    full_rows.append(
        _train_hybrid_variant(
            label="model_c_no_source",
            config=_with_loss_overrides(
                enhanced_base_config,
                {
                    "source_loss_weight": 0.0,
                },
            ),
            repo_root=repo_root,
            experiment_directory=full_root / "model_c_no_source",
            ood_payload=hybrid_ood,
        )
    )
    write_csv_rows(config.output_directory / "full_model_comparison.csv", list(full_rows[0].keys()), full_rows)
    _write_full_comparison_plot(config.output_directory / "full_model_test_mae.png", full_rows, metric_key="test_mean_mae")
    if any(row["ood_mean_mae"] != "" for row in full_rows):
        _write_full_comparison_plot(config.output_directory / "full_model_ood_mae.png", full_rows, metric_key="ood_mean_mae")

    sensitivity_rows: list[dict[str, Any]] = []
    sensitivity_root = config.output_directory / "weight_sensitivity"
    ensure_directory(sensitivity_root)
    enhanced_boundary_weight = float(enhanced_base_config.losses.get("boundary_loss_weight", 0.0))
    enhanced_source_weight = float(enhanced_base_config.losses.get("source_loss_weight", 0.0))

    for boundary_weight in config.boundary_loss_weights:
        sensitivity_rows.append(
            _train_hybrid_variant(
                label=f"boundary_sweep_{_weight_tag(boundary_weight)}",
                config=_with_loss_overrides(
                    enhanced_base_config,
                    {
                        "boundary_loss_weight": float(boundary_weight),
                        "source_loss_weight": enhanced_source_weight,
                    },
                ),
                repo_root=repo_root,
                experiment_directory=sensitivity_root / f"boundary_{_weight_tag(boundary_weight)}",
                ood_payload=hybrid_ood,
            )
        )

    for source_weight in config.source_loss_weights:
        sensitivity_rows.append(
            _train_hybrid_variant(
                label=f"source_sweep_{_weight_tag(source_weight)}",
                config=_with_loss_overrides(
                    enhanced_base_config,
                    {
                        "boundary_loss_weight": enhanced_boundary_weight,
                        "source_loss_weight": float(source_weight),
                    },
                ),
                repo_root=repo_root,
                experiment_directory=sensitivity_root / f"source_{_weight_tag(source_weight)}",
                ood_payload=hybrid_ood,
            )
        )
    write_csv_rows(config.output_directory / "weight_sensitivity.csv", list(sensitivity_rows[0].keys()), sensitivity_rows)
    _write_weight_sensitivity_plot(
        config.output_directory / "boundary_weight_sensitivity.png",
        sensitivity_rows,
        sweep_prefix="boundary_sweep_",
        weight_key="boundary_loss_weight",
    )
    _write_weight_sensitivity_plot(
        config.output_directory / "source_weight_sensitivity.png",
        sensitivity_rows,
        sweep_prefix="source_sweep_",
        weight_key="source_loss_weight",
    )

    reduced_rows: list[dict[str, Any]] = []
    reduced_root = config.output_directory / "reduced_data"
    ensure_directory(reduced_root)
    for subset_seed in config.subset_seeds:
        for train_design_count in config.train_design_counts:
            selected_baseline_design_ids = _selected_design_ids_from_tabular(
                baseline_dataset,
                train_design_count,
                subset_seed,
            )
            selected_hybrid_design_ids = _selected_design_ids_from_hybrid(
                hybrid_dataset,
                train_design_count,
                subset_seed,
            )
            selected_enhanced_design_ids = _selected_design_ids_from_hybrid(
                enhanced_dataset,
                train_design_count,
                subset_seed,
            )
            if selected_baseline_design_ids != selected_hybrid_design_ids or selected_baseline_design_ids != selected_enhanced_design_ids:
                raise ValueError("Baseline, current hybrid, and enhanced hybrid subsets diverged for the same train subset seed.")

            subset_tag = f"train_{train_design_count:02d}/subset_seed_{subset_seed:03d}"
            reduced_rows.append(
                _train_baseline_variant(
                    label="model_a_baseline",
                    config=replace(
                        baseline_base_config,
                        data_subset={"train": train_design_count},
                        data_subset_seed=subset_seed,
                    ),
                    repo_root=repo_root,
                    experiment_directory=reduced_root / "model_a_baseline" / subset_tag,
                    ood_payload=baseline_ood,
                    train_design_count=train_design_count,
                    subset_seed=subset_seed,
                    selected_design_ids=selected_baseline_design_ids,
                )
            )
            reduced_rows.append(
                _train_hybrid_variant(
                    label="model_b_current",
                    config=replace(
                        hybrid_base_config,
                        data_subset={"train": train_design_count},
                        data_subset_seed=subset_seed,
                    ),
                    repo_root=repo_root,
                    experiment_directory=reduced_root / "model_b_current" / subset_tag,
                    ood_payload=hybrid_ood,
                    train_design_count=train_design_count,
                    subset_seed=subset_seed,
                    selected_design_ids=selected_hybrid_design_ids,
                )
            )
            reduced_rows.append(
                _train_hybrid_variant(
                    label="model_c_enhanced",
                    config=replace(
                        enhanced_base_config,
                        data_subset={"train": train_design_count},
                        data_subset_seed=subset_seed,
                    ),
                    repo_root=repo_root,
                    experiment_directory=reduced_root / "model_c_enhanced" / subset_tag,
                    ood_payload=hybrid_ood,
                    train_design_count=train_design_count,
                    subset_seed=subset_seed,
                    selected_design_ids=selected_enhanced_design_ids,
                )
            )

    write_csv_rows(config.output_directory / "reduced_data_per_run.csv", list(reduced_rows[0].keys()), reduced_rows)
    reduced_summary_rows = _aggregate_reduced_rows(reduced_rows)
    write_csv_rows(
        config.output_directory / "reduced_data_summary.csv",
        list(reduced_summary_rows[0].keys()),
        reduced_summary_rows,
    )
    _write_reduced_data_plot(config.output_directory / "reduced_data_test_mae.png", reduced_summary_rows, metric_key="test_mean_mae_mean")
    if any(row["ood_mean_mae_mean"] != "" for row in reduced_summary_rows):
        _write_reduced_data_plot(config.output_directory / "reduced_data_ood_mae.png", reduced_summary_rows, metric_key="ood_mean_mae_mean")

    study_summary = _build_study_summary(
        config=config,
        full_rows=full_rows,
        sensitivity_rows=sensitivity_rows,
        reduced_rows=reduced_rows,
        reduced_summary_rows=reduced_summary_rows,
        repo_root=repo_root,
    )
    write_json(config.output_directory / "study_summary.json", study_summary)
    return study_summary


def _train_baseline_variant(
    *,
    label: str,
    config: TrainingConfig,
    repo_root: Path,
    experiment_directory: Path,
    ood_payload: dict[str, Any] | None,
    train_design_count: int | None = None,
    subset_seed: int | None = None,
    selected_design_ids: list[str] | None = None,
) -> dict[str, Any]:
    summary = train_from_config(
        replace(
            config,
            experiment_directory=experiment_directory,
            overwrite_output=True,
        ),
        repo_root,
    )
    row: dict[str, Any] = {
        "model_label": label,
        "family": "baseline",
        "train_design_count": train_design_count if train_design_count is not None else "full",
        "subset_seed": subset_seed if subset_seed is not None else "",
        "selected_train_design_ids": ",".join(selected_design_ids or []),
        "checkpoint_path": summary["checkpoint_path"],
        "best_epoch": summary["best_epoch"],
        "residual_loss_weight": "",
        "boundary_loss_weight": "",
        "source_loss_weight": "",
        "val_mean_mae": summary["split_metrics"]["val"]["overall"]["mean_mae"],
        "val_mean_rmse": summary["split_metrics"]["val"]["overall"]["mean_rmse"],
        "val_mean_relative_error": summary["split_metrics"]["val"]["overall"]["mean_relative_error"],
        "test_mean_mae": summary["split_metrics"]["test"]["overall"]["mean_mae"],
        "test_mean_rmse": summary["split_metrics"]["test"]["overall"]["mean_rmse"],
        "test_mean_relative_error": summary["split_metrics"]["test"]["overall"]["mean_relative_error"],
        "test_field_mean_complex_mae": "",
        "test_predicted_residual_mean": "",
        "test_predicted_boundary_mean": "",
        "test_predicted_source_mean": "",
        "ood_mean_mae": "",
        "ood_mean_rmse": "",
        "ood_mean_relative_error": "",
        "ood_field_mean_complex_mae": "",
        "ood_predicted_residual_mean": "",
        "ood_predicted_boundary_mean": "",
        "ood_predicted_source_mean": "",
    }
    for target, metrics in summary["split_metrics"]["test"]["per_target"].items():
        row[f"test_{target}_mae"] = metrics["mae"]
    if ood_payload is not None:
        predictor = SurrogatePredictor.from_checkpoint(experiment_directory / "best_checkpoint.pt")
        ood_metrics = _evaluate_tabular_ood(predictor, ood_payload)
        row.update(ood_metrics)
    return row


def _train_hybrid_variant(
    *,
    label: str,
    config: HybridTrainingConfig,
    repo_root: Path,
    experiment_directory: Path,
    ood_payload: dict[str, Any] | None,
    train_design_count: int | None = None,
    subset_seed: int | None = None,
    selected_design_ids: list[str] | None = None,
) -> dict[str, Any]:
    summary = train_hybrid_from_config(
        replace(
            config,
            experiment_directory=experiment_directory,
            overwrite_output=True,
        ),
        repo_root,
    )
    row: dict[str, Any] = {
        "model_label": label,
        "family": "hybrid",
        "train_design_count": train_design_count if train_design_count is not None else "full",
        "subset_seed": subset_seed if subset_seed is not None else "",
        "selected_train_design_ids": ",".join(selected_design_ids or []),
        "checkpoint_path": summary["checkpoint_path"],
        "best_epoch": summary["best_epoch"],
        "residual_loss_weight": summary["loss_weights"]["residual_loss_weight"],
        "boundary_loss_weight": summary["loss_weights"]["boundary_loss_weight"],
        "source_loss_weight": summary["loss_weights"]["source_loss_weight"],
        "val_mean_mae": summary["split_summary"]["val"]["scalar_metrics"]["overall"]["mean_mae"],
        "val_mean_rmse": summary["split_summary"]["val"]["scalar_metrics"]["overall"]["mean_rmse"],
        "val_mean_relative_error": summary["split_summary"]["val"]["scalar_metrics"]["overall"]["mean_relative_error"],
        "test_mean_mae": summary["split_summary"]["test"]["scalar_metrics"]["overall"]["mean_mae"],
        "test_mean_rmse": summary["split_summary"]["test"]["scalar_metrics"]["overall"]["mean_rmse"],
        "test_mean_relative_error": summary["split_summary"]["test"]["scalar_metrics"]["overall"]["mean_relative_error"],
        "test_field_mean_complex_mae": summary["split_summary"]["test"]["field_metrics"]["mean_complex_mae"],
        "test_predicted_residual_mean": summary["split_summary"]["test"]["predicted_residual"]["mean"],
        "test_predicted_boundary_mean": summary["split_summary"]["test"]["predicted_boundary"]["mean"],
        "test_predicted_source_mean": summary["split_summary"]["test"]["predicted_source"]["mean"],
        "ood_mean_mae": "",
        "ood_mean_rmse": "",
        "ood_mean_relative_error": "",
        "ood_field_mean_complex_mae": "",
        "ood_predicted_residual_mean": "",
        "ood_predicted_boundary_mean": "",
        "ood_predicted_source_mean": "",
    }
    for target, metrics in summary["split_summary"]["test"]["scalar_metrics"]["per_target"].items():
        row[f"test_{target}_mae"] = metrics["mae"]
    if ood_payload is not None:
        predictor = HybridPredictor.from_checkpoint(experiment_directory / "best_checkpoint.pt")
        row.update(_evaluate_hybrid_ood(predictor, ood_payload))
    return row


def _evaluate_tabular_ood(predictor: SurrogatePredictor, ood_payload: dict[str, Any]) -> dict[str, float]:
    prediction = predictor.predict(ood_payload["features"])
    metrics = compute_regression_metrics(
        reference=ood_payload["targets"],
        prediction=prediction.predictions,
        target_columns=ood_payload["target_columns"],
    )
    row: dict[str, float] = {
        "ood_mean_mae": metrics["overall"]["mean_mae"],
        "ood_mean_rmse": metrics["overall"]["mean_rmse"],
        "ood_mean_relative_error": metrics["overall"]["mean_relative_error"],
    }
    for target in ood_payload["target_columns"]:
        row[f"ood_{target}_mae"] = metrics["per_target"][target]["mae"]
    return row


def _evaluate_hybrid_ood(predictor: HybridPredictor, ood_payload: dict[str, Any]) -> dict[str, float]:
    result = predictor.predict_full(ood_payload["features"])
    scalar_metrics = compute_regression_metrics(
        reference=ood_payload["scalar_targets"],
        prediction=result.scalar_predictions,
        target_columns=ood_payload["target_columns"],
    )
    field_metrics = _field_metrics(ood_payload["field_targets"], result.field_predictions)
    residual_stats = _residual_summary(
        field_prediction=result.field_predictions,
        epsilon_profile=ood_payload["epsilon_profiles"],
        physics_mask=ood_payload["physics_masks"],
        wavelengths=ood_payload["features"][:, ood_payload["feature_columns"].index("wavelength")],
        dx=float(ood_payload["dx"]),
    )
    boundary_stats = _boundary_summary(
        field_prediction=result.field_predictions,
        split=ood_payload["split"],
        dataset=ood_payload["dataset"],
        predictor=predictor,
    )
    source_stats = _source_summary(
        field_prediction=result.field_predictions,
        split=ood_payload["split"],
        dataset=ood_payload["dataset"],
        predictor=predictor,
    )
    row: dict[str, float] = {
        "ood_mean_mae": scalar_metrics["overall"]["mean_mae"],
        "ood_mean_rmse": scalar_metrics["overall"]["mean_rmse"],
        "ood_mean_relative_error": scalar_metrics["overall"]["mean_relative_error"],
        "ood_field_mean_complex_mae": field_metrics["mean_complex_mae"],
        "ood_predicted_residual_mean": residual_stats["global_mean"],
        "ood_predicted_boundary_mean": boundary_stats["predicted_global_mean"],
        "ood_predicted_source_mean": source_stats["predicted_global_mean"],
    }
    for target in ood_payload["target_columns"]:
        row[f"ood_{target}_mae"] = scalar_metrics["per_target"][target]["mae"]
    return row


def _load_ood_tabular(dataset_directory: Path) -> dict[str, Any]:
    metadata = load_json(dataset_directory / "dataset_metadata.json")
    rows = read_csv_rows(dataset_directory / "dataset.csv")
    features = np.asarray(
        [[float(row[column]) for column in metadata["feature_columns"]] for row in rows],
        dtype=np.float64,
    )
    targets = np.asarray(
        [[float(row[column]) for column in metadata["target_columns"]] for row in rows],
        dtype=np.float64,
    )
    return {
        "feature_columns": list(metadata["feature_columns"]),
        "target_columns": list(metadata["target_columns"]),
        "features": features,
        "targets": targets,
        "rows": rows,
    }


def _load_ood_hybrid(dataset_directory: Path) -> dict[str, Any]:
    dataset = load_hybrid_dataset(dataset_directory)
    split = _merge_hybrid_splits(dataset)
    return {
        "dataset": dataset,
        "split": split,
        "feature_columns": dataset.feature_columns,
        "target_columns": dataset.scalar_target_columns,
        "features": split.features,
        "scalar_targets": split.scalar_targets,
        "field_targets": split.field_targets,
        "epsilon_profiles": split.epsilon_profile,
        "physics_masks": split.physics_mask,
        "dx": dataset.dx,
    }


def _merge_hybrid_splits(dataset: Any) -> HybridSplit:
    rows: list[dict[str, str]] = []
    features: list[np.ndarray] = []
    scalar_targets: list[np.ndarray] = []
    field_targets: list[np.ndarray] = []
    epsilon_profile: list[np.ndarray] = []
    physics_mask: list[np.ndarray] = []
    background_mask: list[np.ndarray] = []
    source_side_mask: list[np.ndarray] = []
    transmission_side_mask: list[np.ndarray] = []
    reference_residual_mean: list[np.ndarray] = []
    reference_residual_max: list[np.ndarray] = []
    for split in dataset.splits.values():
        if split.features.shape[0] == 0:
            continue
        rows.extend(split.rows)
        features.append(split.features)
        scalar_targets.append(split.scalar_targets)
        field_targets.append(split.field_targets)
        epsilon_profile.append(split.epsilon_profile)
        physics_mask.append(split.physics_mask)
        background_mask.append(split.background_mask)
        source_side_mask.append(split.source_side_mask)
        transmission_side_mask.append(split.transmission_side_mask)
        reference_residual_mean.append(split.reference_residual_mean)
        reference_residual_max.append(split.reference_residual_max)
    return HybridSplit(
        features=np.concatenate(features, axis=0),
        scalar_targets=np.concatenate(scalar_targets, axis=0),
        field_targets=np.concatenate(field_targets, axis=0),
        epsilon_profile=np.concatenate(epsilon_profile, axis=0),
        physics_mask=np.concatenate(physics_mask, axis=0),
        background_mask=np.concatenate(background_mask, axis=0),
        source_side_mask=np.concatenate(source_side_mask, axis=0),
        transmission_side_mask=np.concatenate(transmission_side_mask, axis=0),
        reference_residual_mean=np.concatenate(reference_residual_mean, axis=0),
        reference_residual_max=np.concatenate(reference_residual_max, axis=0),
        rows=rows,
    )


def _selected_design_ids_from_tabular(dataset: Any, train_design_count: int, subset_seed: int) -> list[str]:
    limited = apply_tabular_design_limits_with_seed(dataset, {"train": train_design_count}, selection_seed=subset_seed)
    return sorted({row["design_id"] for row in limited.train.rows})


def _selected_design_ids_from_hybrid(dataset: Any, train_design_count: int, subset_seed: int) -> list[str]:
    limited = apply_hybrid_design_limits_with_seed(dataset, {"train": train_design_count}, selection_seed=subset_seed)
    return sorted({row["design_id"] for row in limited.train.rows})


def _with_loss_overrides(config: HybridTrainingConfig, overrides: dict[str, float]) -> HybridTrainingConfig:
    return replace(config, losses={**config.losses, **overrides})


def _aggregate_reduced_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["model_label"]), int(row["train_design_count"])), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (model_label, train_design_count), members in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        row: dict[str, Any] = {
            "model_label": model_label,
            "train_design_count": train_design_count,
            "num_subset_seeds": len(members),
        }
        for metric_key in [
            "test_mean_mae",
            "test_mean_rmse",
            "test_mean_relative_error",
            "test_field_mean_complex_mae",
            "test_predicted_residual_mean",
            "test_predicted_boundary_mean",
            "test_predicted_source_mean",
            "ood_mean_mae",
            "ood_mean_rmse",
            "ood_mean_relative_error",
            "ood_field_mean_complex_mae",
            "ood_predicted_residual_mean",
            "ood_predicted_boundary_mean",
            "ood_predicted_source_mean",
        ]:
            values = _numeric_values(members, metric_key)
            row[f"{metric_key}_mean"] = float(np.mean(values)) if values else ""
            row[f"{metric_key}_std"] = float(np.std(values)) if values else ""
        summary_rows.append(row)
    return summary_rows


def _build_study_summary(
    *,
    config: EnhancedHybridStudyConfig,
    full_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    reduced_rows: list[dict[str, Any]],
    reduced_summary_rows: list[dict[str, Any]],
    repo_root: Path,
) -> dict[str, Any]:
    full_lookup = {row["model_label"]: row for row in full_rows}
    model_c = full_lookup["model_c_enhanced"]
    model_b = full_lookup["model_b_current"]
    model_a = full_lookup["model_a_baseline"]
    no_boundary = full_lookup["model_c_no_boundary"]
    no_source = full_lookup["model_c_no_source"]

    reduced_lookup = {
        (row["model_label"], int(row["train_design_count"])): row
        for row in reduced_summary_rows
    }
    counts_where_c_beats_b = sum(
        float(reduced_lookup[("model_c_enhanced", count)]["test_mean_mae_mean"])
        < float(reduced_lookup[("model_b_current", count)]["test_mean_mae_mean"])
        for count in config.train_design_counts
    )
    counts_where_c_beats_a = sum(
        float(reduced_lookup[("model_c_enhanced", count)]["test_mean_mae_mean"])
        < float(reduced_lookup[("model_a_baseline", count)]["test_mean_mae_mean"])
        for count in config.train_design_counts
    )
    counts_where_c_beats_b_ood = sum(
        float(reduced_lookup[("model_c_enhanced", count)]["ood_mean_mae_mean"])
        < float(reduced_lookup[("model_b_current", count)]["ood_mean_mae_mean"])
        for count in config.train_design_counts
    )
    counts_where_c_beats_a_ood = sum(
        float(reduced_lookup[("model_c_enhanced", count)]["ood_mean_mae_mean"])
        < float(reduced_lookup[("model_a_baseline", count)]["ood_mean_mae_mean"])
        for count in config.train_design_counts
    )
    best_boundary_row = min(
        [row for row in sensitivity_rows if str(row["model_label"]).startswith("boundary_sweep_")],
        key=lambda row: float(row["test_mean_mae"]),
    )
    best_source_row = min(
        [row for row in sensitivity_rows if str(row["model_label"]).startswith("source_sweep_")],
        key=lambda row: float(row["test_mean_mae"]),
    )

    return {
        "baseline_training_config": _relative_to_repo(config.baseline_training_config, repo_root),
        "hybrid_training_config": _relative_to_repo(config.hybrid_training_config, repo_root),
        "enhanced_training_config": _relative_to_repo(config.enhanced_training_config, repo_root),
        "output_directory": _relative_to_repo(config.output_directory, repo_root),
        "train_design_counts": config.train_design_counts,
        "subset_seeds": config.subset_seeds,
        "boundary_loss_weights": config.boundary_loss_weights,
        "source_loss_weights": config.source_loss_weights,
        "full_data": {
            "model_a_baseline": _summary_metrics_from_row(model_a),
            "model_b_current": _summary_metrics_from_row(model_b),
            "model_c_enhanced": _summary_metrics_from_row(model_c),
            "model_c_no_boundary": _summary_metrics_from_row(no_boundary),
            "model_c_no_source": _summary_metrics_from_row(no_source),
        },
        "full_data_deltas": {
            "model_c_minus_model_b_test_mean_mae": float(model_c["test_mean_mae"]) - float(model_b["test_mean_mae"]),
            "model_c_minus_model_a_test_mean_mae": float(model_c["test_mean_mae"]) - float(model_a["test_mean_mae"]),
            "model_c_minus_model_b_ood_mean_mae": _difference_or_empty(model_c["ood_mean_mae"], model_b["ood_mean_mae"]),
            "model_c_minus_model_a_ood_mean_mae": _difference_or_empty(model_c["ood_mean_mae"], model_a["ood_mean_mae"]),
            "remove_boundary_test_mean_mae_delta": float(no_boundary["test_mean_mae"]) - float(model_c["test_mean_mae"]),
            "remove_source_test_mean_mae_delta": float(no_source["test_mean_mae"]) - float(model_c["test_mean_mae"]),
        },
        "weight_sensitivity": {
            "best_boundary_weight_by_test_mae": {
                "boundary_loss_weight": float(best_boundary_row["boundary_loss_weight"]),
                "test_mean_mae": float(best_boundary_row["test_mean_mae"]),
                "ood_mean_mae": _as_float_or_empty(best_boundary_row["ood_mean_mae"]),
            },
            "best_source_weight_by_test_mae": {
                "source_loss_weight": float(best_source_row["source_loss_weight"]),
                "test_mean_mae": float(best_source_row["test_mean_mae"]),
                "ood_mean_mae": _as_float_or_empty(best_source_row["ood_mean_mae"]),
            },
        },
        "reduced_data": {
            "model_c_beats_model_b_on_test_counts": {
                "count": counts_where_c_beats_b,
                "total": len(config.train_design_counts),
            },
            "model_c_beats_model_a_on_test_counts": {
                "count": counts_where_c_beats_a,
                "total": len(config.train_design_counts),
            },
            "model_c_beats_model_b_on_ood_counts": {
                "count": counts_where_c_beats_b_ood,
                "total": len(config.train_design_counts),
            },
            "model_c_beats_model_a_on_ood_counts": {
                "count": counts_where_c_beats_a_ood,
                "total": len(config.train_design_counts),
            },
        },
        "artifacts": {
            "full_model_comparison": "full_model_comparison.csv",
            "weight_sensitivity": "weight_sensitivity.csv",
            "reduced_data_per_run": "reduced_data_per_run.csv",
            "reduced_data_summary": "reduced_data_summary.csv",
            "full_model_test_plot": "full_model_test_mae.png",
            "full_model_ood_plot": "full_model_ood_mae.png",
            "reduced_data_test_plot": "reduced_data_test_mae.png",
            "reduced_data_ood_plot": "reduced_data_ood_mae.png",
        },
        "interpretation": (
            "Model C is the same reduced centerline hybrid as Model B, but with added boundary-aware and "
            "source-aware penalties derived from the current scalar outgoing-wave proxy and source-side plane-wave structure. "
            "These remain benchmark-specific, reduced losses rather than a full-domain PINN formulation."
        ),
        "num_reduced_runs": len(reduced_rows),
    }


def _field_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    complex_error = np.sqrt(np.sum((prediction - reference) ** 2, axis=-1))
    return {
        "mean_complex_mae": float(np.mean(np.abs(complex_error))),
    }


def _residual_summary(
    *,
    field_prediction: np.ndarray,
    epsilon_profile: np.ndarray,
    physics_mask: np.ndarray,
    wavelengths: np.ndarray,
    dx: float,
) -> dict[str, float]:
    from ai.operators.helmholtz_1d import discrete_centerline_residual_numpy, residual_statistics_numpy

    residual = discrete_centerline_residual_numpy(field_prediction, epsilon_profile, wavelengths, dx)
    stats = residual_statistics_numpy(residual, physics_mask)
    return {
        "global_mean": float(stats["global_mean"]),
        "global_max": float(stats["global_max"]),
    }


def _boundary_summary(
    *,
    field_prediction: np.ndarray,
    split: HybridSplit,
    dataset: Any,
    predictor: HybridPredictor,
) -> dict[str, Any]:
    boundary_mask = build_boundary_region_mask(
        split=split,
        boundary_region_width=_boundary_region_width(predictor, dataset),
    )
    background_epsilon = np.asarray(
        [
            float(dataset.metadata["background_permittivity"]["real"]),
            float(dataset.metadata["background_permittivity"]["imag"]),
        ],
        dtype=np.float64,
    )
    predicted = boundary_wave_statistics_numpy(
        field=field_prediction,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        boundary_mask=boundary_mask,
        background_epsilon=background_epsilon,
        dx=dataset.dx,
    )
    reference = boundary_wave_statistics_numpy(
        field=split.field_targets,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        boundary_mask=boundary_mask,
        background_epsilon=background_epsilon,
        dx=dataset.dx,
    )
    return {
        "predicted_global_mean": float(predicted["global_mean"]),
        "predicted_global_max": float(predicted["global_max"]),
        "reference_global_mean": float(reference["global_mean"]),
        "reference_global_max": float(reference["global_max"]),
    }


def _source_summary(
    *,
    field_prediction: np.ndarray,
    split: HybridSplit,
    dataset: Any,
    predictor: HybridPredictor,
) -> dict[str, Any]:
    source_position = _source_x_position(predictor, dataset)
    source_mask = build_source_region_mask(
        split=split,
        positions=dataset.x_positions,
        source_x_position_value=source_position,
        boundary_region_width=_boundary_region_width(predictor, dataset),
    )
    background_epsilon = np.asarray(
        [
            float(dataset.metadata["background_permittivity"]["real"]),
            float(dataset.metadata["background_permittivity"]["imag"]),
        ],
        dtype=np.float64,
    )
    predicted = source_consistency_statistics_numpy(
        field=field_prediction,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        source_mask=source_mask,
        x_positions=dataset.x_positions,
        source_x_position=source_position,
        background_epsilon=background_epsilon,
        dx=dataset.dx,
    )
    reference = source_consistency_statistics_numpy(
        field=split.field_targets,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        source_mask=source_mask,
        x_positions=dataset.x_positions,
        source_x_position=source_position,
        background_epsilon=background_epsilon,
        dx=dataset.dx,
    )
    return {
        "predicted_global_mean": float(predicted["global_mean"]),
        "predicted_global_max": float(predicted["global_max"]),
        "reference_global_mean": float(reference["global_mean"]),
        "reference_global_max": float(reference["global_max"]),
    }


def _boundary_region_width(predictor: HybridPredictor, dataset: Any) -> int:
    if "boundary_region_width" in predictor.physics_regions:
        return int(predictor.physics_regions["boundary_region_width"])
    if "boundary_region_width" in predictor.losses:
        return int(predictor.losses["boundary_region_width"])
    return int(dataset.metadata.get("edge_exclusion_cells", 1))


def _source_x_position(predictor: HybridPredictor, dataset: Any) -> float:
    source_region_index = None
    if "source_region_index" in predictor.physics_regions:
        source_region_index = int(predictor.physics_regions["source_region_index"])
    elif "source_region_index" in predictor.losses:
        source_region_index = int(predictor.losses["source_region_index"])
    return source_x_position(dataset.metadata, source_region_index)


def _validate_train_design_counts(
    train_design_counts: list[int],
    baseline_dataset: Any,
    hybrid_dataset: Any,
    enhanced_dataset: Any,
) -> None:
    max_baseline = len({row["design_id"] for row in baseline_dataset.train.rows})
    max_hybrid = len({row["design_id"] for row in hybrid_dataset.train.rows})
    max_enhanced = len({row["design_id"] for row in enhanced_dataset.train.rows})
    limit = min(max_baseline, max_hybrid, max_enhanced)
    if any(count <= 0 or count > limit for count in train_design_counts):
        raise ValueError(f"Requested train design counts must be in [1, {limit}] for the current datasets.")


def _write_full_comparison_plot(output_path: Path, rows: list[dict[str, Any]], *, metric_key: str) -> None:
    labels = [str(row["model_label"]) for row in rows]
    values = [float(row[metric_key]) for row in rows if row[metric_key] != ""]
    if len(values) != len(rows):
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(np.arange(len(rows)), values, color=["tab:gray", "tab:blue", "tab:green", "tab:orange", "tab:red"][: len(rows)])
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(metric_key.replace("_", " "))
    ax.set_title(metric_key.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_weight_sensitivity_plot(
    output_path: Path,
    rows: list[dict[str, Any]],
    *,
    sweep_prefix: str,
    weight_key: str,
) -> None:
    subset = [row for row in rows if str(row["model_label"]).startswith(sweep_prefix)]
    subset.sort(key=lambda row: float(row[weight_key]))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(
        [float(row[weight_key]) for row in subset],
        [float(row["test_mean_mae"]) for row in subset],
        marker="o",
        label="test mean MAE",
    )
    if all(row["ood_mean_mae"] != "" for row in subset):
        ax.plot(
            [float(row[weight_key]) for row in subset],
            [float(row["ood_mean_mae"]) for row in subset],
            marker="s",
            label="OOD mean MAE",
        )
    ax.set_xlabel(weight_key)
    ax.set_ylabel("Mean MAE")
    ax.set_title(weight_key.replace("_", " ").title())
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_reduced_data_plot(output_path: Path, rows: list[dict[str, Any]], *, metric_key: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    model_order = ["model_a_baseline", "model_b_current", "model_c_enhanced"]
    colors = {
        "model_a_baseline": "tab:gray",
        "model_b_current": "tab:blue",
        "model_c_enhanced": "tab:green",
    }
    for model_label in model_order:
        subset = [row for row in rows if row["model_label"] == model_label and row[metric_key] != ""]
        subset.sort(key=lambda row: int(row["train_design_count"]))
        ax.errorbar(
            [int(row["train_design_count"]) for row in subset],
            [float(row[metric_key]) for row in subset],
            yerr=[float(row[f"{metric_key[:-5]}_std"]) for row in subset],
            marker="o",
            linewidth=2.0,
            color=colors[model_label],
            label=model_label,
        )
    ax.set_xlabel("Train designs")
    ax.set_ylabel(metric_key.replace("_", " "))
    ax.set_title(metric_key.replace("_", " ").title())
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _summary_metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "test_mean_mae": float(row["test_mean_mae"]),
        "test_mean_rmse": float(row["test_mean_rmse"]),
        "test_mean_relative_error": float(row["test_mean_relative_error"]),
        "test_field_mean_complex_mae": _as_float_or_empty(row["test_field_mean_complex_mae"]),
        "test_predicted_residual_mean": _as_float_or_empty(row["test_predicted_residual_mean"]),
        "test_predicted_boundary_mean": _as_float_or_empty(row["test_predicted_boundary_mean"]),
        "test_predicted_source_mean": _as_float_or_empty(row["test_predicted_source_mean"]),
        "ood_mean_mae": _as_float_or_empty(row["ood_mean_mae"]),
    }


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key, "")
        if value == "":
            continue
        values.append(float(value))
    return values


def _weight_tag(weight: float) -> str:
    return f"{weight:.6f}".replace(".", "_")


def _difference_or_empty(left: Any, right: Any) -> float | str:
    if left == "" or right == "":
        return ""
    return float(left) - float(right)


def _as_float_or_empty(value: Any) -> float | str:
    if value == "":
        return ""
    return float(value)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
