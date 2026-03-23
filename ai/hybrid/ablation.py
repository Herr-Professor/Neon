from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.datasets.tabular import apply_design_limits_with_seed, load_tabular_dataset
from ai.hybrid.dataset import apply_design_limits_with_seed as apply_hybrid_design_limits_with_seed
from ai.hybrid.dataset import load_hybrid_dataset
from ai.hybrid.inference import HybridPredictor
from ai.hybrid.workflow import load_hybrid_training_config, train_hybrid_from_config
from ai.inference.surrogate import SurrogatePredictor
from ai.training.workflow import compute_regression_metrics, load_training_config, train_from_config
from ai.utils import ensure_directory, load_json, read_csv_rows, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class HybridAblationConfig:
    baseline_training_config: Path
    hybrid_training_config: Path
    baseline_ood_dataset_directory: Path | None
    hybrid_ood_dataset_directory: Path | None
    output_directory: Path
    overwrite_output: bool
    train_design_counts: list[int]
    subset_seeds: list[int]
    physics_weights: list[float]


def load_hybrid_ablation_config(config_path: Path, repo_root: Path) -> HybridAblationConfig:
    payload = load_json(config_path)
    return HybridAblationConfig(
        baseline_training_config=resolve_repo_path(repo_root, payload["baseline_training_config"]),
        hybrid_training_config=resolve_repo_path(repo_root, payload["hybrid_training_config"]),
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
        physics_weights=[float(value) for value in payload["physics_weights"]],
    )


def run_hybrid_ablation_study(config: HybridAblationConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)

    baseline_base_config = load_training_config(config.baseline_training_config, repo_root)
    hybrid_base_config = load_hybrid_training_config(config.hybrid_training_config, repo_root)
    baseline_dataset = load_tabular_dataset(baseline_base_config.dataset_directory)
    hybrid_dataset = load_hybrid_dataset(hybrid_base_config.dataset_directory)

    _validate_train_design_counts(config.train_design_counts, baseline_dataset, hybrid_dataset)

    baseline_ood = _load_ood_tabular(config.baseline_ood_dataset_directory) if config.baseline_ood_dataset_directory else None
    hybrid_ood = _load_ood_hybrid(config.hybrid_ood_dataset_directory) if config.hybrid_ood_dataset_directory else None

    per_run_rows: list[dict[str, Any]] = []
    run_root = config.output_directory / "runs"
    ensure_directory(run_root)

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
            if selected_baseline_design_ids != selected_hybrid_design_ids:
                raise ValueError("Baseline and hybrid subset selection diverged for the same train subset seed.")

            baseline_experiment_directory = (
                run_root / "baseline" / f"train_{train_design_count:02d}" / f"subset_seed_{subset_seed:03d}"
            )
            baseline_config = replace(
                baseline_base_config,
                experiment_directory=baseline_experiment_directory,
                overwrite_output=True,
                data_subset={"train": train_design_count},
                data_subset_seed=subset_seed,
            )
            baseline_summary = train_from_config(baseline_config, repo_root)
            baseline_predictor = SurrogatePredictor.from_checkpoint(baseline_experiment_directory / "best_checkpoint.pt")
            baseline_ood_metrics = _evaluate_tabular_ood(baseline_predictor, baseline_ood) if baseline_ood is not None else None
            per_run_rows.append(
                _build_baseline_row(
                    baseline_summary=baseline_summary,
                    train_design_count=train_design_count,
                    subset_seed=subset_seed,
                    selected_design_ids=selected_baseline_design_ids,
                    ood_metrics=baseline_ood_metrics,
                )
            )

            for physics_weight in config.physics_weights:
                hybrid_experiment_directory = (
                    run_root
                    / "hybrid"
                    / f"train_{train_design_count:02d}"
                    / f"subset_seed_{subset_seed:03d}"
                    / f"physics_{_weight_tag(physics_weight)}"
                )
                hybrid_config = replace(
                    hybrid_base_config,
                    experiment_directory=hybrid_experiment_directory,
                    overwrite_output=True,
                    data_subset={"train": train_design_count},
                    data_subset_seed=subset_seed,
                    losses={**hybrid_base_config.losses, "physics_weight": physics_weight},
                )
                hybrid_summary = train_hybrid_from_config(hybrid_config, repo_root)
                hybrid_predictor = HybridPredictor.from_checkpoint(hybrid_experiment_directory / "best_checkpoint.pt")
                hybrid_ood_metrics = _evaluate_hybrid_ood(hybrid_predictor, hybrid_ood) if hybrid_ood is not None else None
                per_run_rows.append(
                    _build_hybrid_row(
                        hybrid_summary=hybrid_summary,
                        train_design_count=train_design_count,
                        subset_seed=subset_seed,
                        selected_design_ids=selected_hybrid_design_ids,
                        physics_weight=physics_weight,
                        ood_metrics=hybrid_ood_metrics,
                    )
                )

    write_csv_rows(
        config.output_directory / "per_run_results.csv",
        list(per_run_rows[0].keys()),
        per_run_rows,
    )

    aggregated_rows = _aggregate_per_run_rows(per_run_rows)
    write_csv_rows(
        config.output_directory / "aggregated_results.csv",
        list(aggregated_rows[0].keys()),
        aggregated_rows,
    )

    val_selected_rows = _build_val_selected_rows(per_run_rows)
    write_csv_rows(
        config.output_directory / "val_selected_per_seed.csv",
        list(val_selected_rows[0].keys()),
        val_selected_rows,
    )
    val_selected_summary_rows = _aggregate_val_selected_rows(val_selected_rows)
    write_csv_rows(
        config.output_directory / "val_selected_summary.csv",
        list(val_selected_summary_rows[0].keys()),
        val_selected_summary_rows,
    )

    _write_accuracy_plot(config.output_directory / "test_mean_mae_vs_train_designs.png", aggregated_rows, metric_key="test_mean_mae_mean")
    if any(row["ood_mean_mae_mean"] != "" for row in aggregated_rows):
        _write_accuracy_plot(config.output_directory / "ood_mean_mae_vs_train_designs.png", aggregated_rows, metric_key="ood_mean_mae_mean")
    _write_delta_heatmap(
        config.output_directory / "hybrid_minus_baseline_test_mae.png",
        aggregated_rows,
        metric_key="test_mean_mae_mean",
        title="Hybrid - Baseline Test Mean MAE",
    )
    if any(row["ood_mean_mae_mean"] != "" for row in aggregated_rows):
        _write_delta_heatmap(
            config.output_directory / "hybrid_minus_baseline_ood_mae.png",
            aggregated_rows,
            metric_key="ood_mean_mae_mean",
            title="Hybrid - Baseline OOD Mean MAE",
        )
    _write_val_selected_plot(config.output_directory / "val_selected_test_mean_mae.png", val_selected_summary_rows)

    summary = _build_study_summary(
        config=config,
        aggregated_rows=aggregated_rows,
        val_selected_rows=val_selected_rows,
        val_selected_summary_rows=val_selected_summary_rows,
        repo_root=repo_root,
    )
    write_json(config.output_directory / "study_summary.json", summary)
    return summary


def _validate_train_design_counts(train_design_counts: list[int], baseline_dataset: Any, hybrid_dataset: Any) -> None:
    max_baseline = len({row["design_id"] for row in baseline_dataset.train.rows})
    max_hybrid = len({row["design_id"] for row in hybrid_dataset.train.rows})
    limit = min(max_baseline, max_hybrid)
    if any(count <= 0 or count > limit for count in train_design_counts):
        raise ValueError(f"Requested train design counts must be in [1, {limit}] for the current datasets.")


def _selected_design_ids_from_tabular(dataset: Any, train_design_count: int, subset_seed: int) -> list[str]:
    limited = apply_design_limits_with_seed(dataset, {"train": train_design_count}, selection_seed=subset_seed)
    return sorted({row["design_id"] for row in limited.train.rows})


def _selected_design_ids_from_hybrid(dataset: Any, train_design_count: int, subset_seed: int) -> list[str]:
    limited = apply_hybrid_design_limits_with_seed(dataset, {"train": train_design_count}, selection_seed=subset_seed)
    return sorted({row["design_id"] for row in limited.train.rows})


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
    rows: list[dict[str, str]] = []
    features: list[np.ndarray] = []
    scalar_targets: list[np.ndarray] = []
    field_targets: list[np.ndarray] = []
    epsilon_profiles: list[np.ndarray] = []
    physics_masks: list[np.ndarray] = []
    for split in dataset.splits.values():
        if split.features.shape[0] == 0:
            continue
        rows.extend(split.rows)
        features.append(split.features)
        scalar_targets.append(split.scalar_targets)
        field_targets.append(split.field_targets)
        epsilon_profiles.append(split.epsilon_profile)
        physics_masks.append(split.physics_mask)
    return {
        "feature_columns": dataset.feature_columns,
        "target_columns": dataset.scalar_target_columns,
        "features": np.concatenate(features, axis=0),
        "scalar_targets": np.concatenate(scalar_targets, axis=0),
        "field_targets": np.concatenate(field_targets, axis=0),
        "epsilon_profiles": np.concatenate(epsilon_profiles, axis=0),
        "physics_masks": np.concatenate(physics_masks, axis=0),
        "dx": dataset.dx,
    }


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
    residual_metrics = _residual_summary(
        field_prediction=result.field_predictions,
        epsilon_profile=ood_payload["epsilon_profiles"],
        physics_mask=ood_payload["physics_masks"],
        wavelengths=ood_payload["features"][:, ood_payload["feature_columns"].index("wavelength")],
        dx=float(ood_payload["dx"]),
    )
    row: dict[str, float] = {
        "ood_mean_mae": scalar_metrics["overall"]["mean_mae"],
        "ood_mean_rmse": scalar_metrics["overall"]["mean_rmse"],
        "ood_mean_relative_error": scalar_metrics["overall"]["mean_relative_error"],
        "ood_field_mean_complex_mae": field_metrics["mean_complex_mae"],
        "ood_predicted_residual_mean": residual_metrics["global_mean"],
    }
    for target in ood_payload["target_columns"]:
        row[f"ood_{target}_mae"] = scalar_metrics["per_target"][target]["mae"]
    return row


def _build_baseline_row(
    *,
    baseline_summary: dict[str, Any],
    train_design_count: int,
    subset_seed: int,
    selected_design_ids: list[str],
    ood_metrics: dict[str, float] | None,
) -> dict[str, Any]:
    val_metrics = baseline_summary["split_metrics"]["val"]["overall"]
    test_metrics = baseline_summary["split_metrics"]["test"]["overall"]
    row: dict[str, Any] = {
        "model_family": "baseline",
        "physics_weight": "",
        "train_design_count": train_design_count,
        "subset_seed": subset_seed,
        "selected_train_design_ids": ",".join(selected_design_ids),
        "checkpoint_path": baseline_summary["checkpoint_path"],
        "best_epoch": baseline_summary["best_epoch"],
        "val_mean_mae": val_metrics["mean_mae"],
        "val_mean_rmse": val_metrics["mean_rmse"],
        "test_mean_mae": test_metrics["mean_mae"],
        "test_mean_rmse": test_metrics["mean_rmse"],
        "test_mean_relative_error": test_metrics["mean_relative_error"],
        "test_field_mean_complex_mae": "",
        "test_predicted_residual_mean": "",
        "ood_mean_mae": "",
        "ood_mean_rmse": "",
        "ood_mean_relative_error": "",
        "ood_field_mean_complex_mae": "",
        "ood_predicted_residual_mean": "",
    }
    for target, metrics in baseline_summary["split_metrics"]["test"]["per_target"].items():
        row[f"test_{target}_mae"] = metrics["mae"]
    if ood_metrics is not None:
        row.update(ood_metrics)
    return row


def _build_hybrid_row(
    *,
    hybrid_summary: dict[str, Any],
    train_design_count: int,
    subset_seed: int,
    selected_design_ids: list[str],
    physics_weight: float,
    ood_metrics: dict[str, float] | None,
) -> dict[str, Any]:
    val_metrics = hybrid_summary["split_summary"]["val"]["scalar_metrics"]["overall"]
    test_scalar_metrics = hybrid_summary["split_summary"]["test"]["scalar_metrics"]["overall"]
    test_field_metrics = hybrid_summary["split_summary"]["test"]["field_metrics"]
    test_residual_metrics = hybrid_summary["split_summary"]["test"]["predicted_residual"]
    row: dict[str, Any] = {
        "model_family": "hybrid",
        "physics_weight": physics_weight,
        "train_design_count": train_design_count,
        "subset_seed": subset_seed,
        "selected_train_design_ids": ",".join(selected_design_ids),
        "checkpoint_path": hybrid_summary["checkpoint_path"],
        "best_epoch": hybrid_summary["best_epoch"],
        "val_mean_mae": val_metrics["mean_mae"],
        "val_mean_rmse": val_metrics["mean_rmse"],
        "test_mean_mae": test_scalar_metrics["mean_mae"],
        "test_mean_rmse": test_scalar_metrics["mean_rmse"],
        "test_mean_relative_error": test_scalar_metrics["mean_relative_error"],
        "test_field_mean_complex_mae": test_field_metrics["mean_complex_mae"],
        "test_predicted_residual_mean": test_residual_metrics["mean"],
        "ood_mean_mae": "",
        "ood_mean_rmse": "",
        "ood_mean_relative_error": "",
        "ood_field_mean_complex_mae": "",
        "ood_predicted_residual_mean": "",
    }
    for target, metrics in hybrid_summary["split_summary"]["test"]["scalar_metrics"]["per_target"].items():
        row[f"test_{target}_mae"] = metrics["mae"]
    if ood_metrics is not None:
        row.update(ood_metrics)
    return row


def _aggregate_per_run_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(
            (
                row["model_family"],
                str(row["physics_weight"]),
                int(row["train_design_count"]),
            ),
            [],
        ).append(row)

    aggregated_rows: list[dict[str, Any]] = []
    for key in sorted(groups.keys(), key=lambda item: (item[0], item[2], item[1])):
        members = groups[key]
        aggregated: dict[str, Any] = {
            "model_family": key[0],
            "physics_weight": "" if key[0] == "baseline" else float(key[1]),
            "train_design_count": key[2],
            "num_subset_seeds": len(members),
        }
        for metric_key in [
            "val_mean_mae",
            "val_mean_rmse",
            "test_mean_mae",
            "test_mean_rmse",
            "test_mean_relative_error",
            "test_field_mean_complex_mae",
            "test_predicted_residual_mean",
            "ood_mean_mae",
            "ood_mean_rmse",
            "ood_mean_relative_error",
            "ood_field_mean_complex_mae",
            "ood_predicted_residual_mean",
        ]:
            values = _numeric_values(members, metric_key)
            aggregated[f"{metric_key}_mean"] = float(np.mean(values)) if values else ""
            aggregated[f"{metric_key}_std"] = float(np.std(values)) if values else ""
        aggregated_rows.append(aggregated)
    return aggregated_rows


def _build_val_selected_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline_lookup = {
        (int(row["train_design_count"]), int(row["subset_seed"])): row
        for row in rows
        if row["model_family"] == "baseline"
    }
    hybrid_groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        if row["model_family"] != "hybrid":
            continue
        hybrid_groups.setdefault((int(row["train_design_count"]), int(row["subset_seed"])), []).append(row)

    comparison_rows: list[dict[str, Any]] = []
    for key in sorted(hybrid_groups.keys()):
        baseline_row = baseline_lookup[key]
        best_hybrid_row = min(
            hybrid_groups[key],
            key=lambda row: (float(row["val_mean_mae"]), float(row["val_mean_rmse"]), float(row["physics_weight"])),
        )
        comparison_rows.append(
            {
                "train_design_count": key[0],
                "subset_seed": key[1],
                "selected_physics_weight": float(best_hybrid_row["physics_weight"]),
                "baseline_test_mean_mae": float(baseline_row["test_mean_mae"]),
                "hybrid_test_mean_mae": float(best_hybrid_row["test_mean_mae"]),
                "test_mean_mae_delta": float(best_hybrid_row["test_mean_mae"]) - float(baseline_row["test_mean_mae"]),
                "baseline_ood_mean_mae": _as_float_or_nan(baseline_row["ood_mean_mae"]),
                "hybrid_ood_mean_mae": _as_float_or_nan(best_hybrid_row["ood_mean_mae"]),
                "ood_mean_mae_delta": _as_float_or_nan(best_hybrid_row["ood_mean_mae"]) - _as_float_or_nan(baseline_row["ood_mean_mae"]),
            }
        )
    return comparison_rows


def _aggregate_val_selected_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["train_design_count"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for train_design_count in sorted(grouped.keys()):
        members = grouped[train_design_count]
        test_deltas = [float(row["test_mean_mae_delta"]) for row in members]
        ood_deltas = [float(row["ood_mean_mae_delta"]) for row in members if np.isfinite(float(row["ood_mean_mae_delta"]))]
        summary_rows.append(
            {
                "train_design_count": train_design_count,
                "num_subset_seeds": len(members),
                "mean_selected_physics_weight": float(np.mean([float(row["selected_physics_weight"]) for row in members])),
                "baseline_test_mean_mae_mean": float(np.mean([float(row["baseline_test_mean_mae"]) for row in members])),
                "hybrid_test_mean_mae_mean": float(np.mean([float(row["hybrid_test_mean_mae"]) for row in members])),
                "test_mean_mae_delta_mean": float(np.mean(test_deltas)),
                "test_mean_mae_delta_std": float(np.std(test_deltas)),
                "hybrid_better_on_test_count": int(sum(delta < 0.0 for delta in test_deltas)),
                "baseline_better_on_test_count": int(sum(delta > 0.0 for delta in test_deltas)),
                "baseline_ood_mean_mae_mean": float(np.mean([float(row["baseline_ood_mean_mae"]) for row in members if np.isfinite(float(row["baseline_ood_mean_mae"]))])) if ood_deltas else "",
                "hybrid_ood_mean_mae_mean": float(np.mean([float(row["hybrid_ood_mean_mae"]) for row in members if np.isfinite(float(row["hybrid_ood_mean_mae"]))])) if ood_deltas else "",
                "ood_mean_mae_delta_mean": float(np.mean(ood_deltas)) if ood_deltas else "",
                "ood_mean_mae_delta_std": float(np.std(ood_deltas)) if ood_deltas else "",
                "hybrid_better_on_ood_count": int(sum(delta < 0.0 for delta in ood_deltas)),
                "baseline_better_on_ood_count": int(sum(delta > 0.0 for delta in ood_deltas)),
            }
        )
    return summary_rows


def _build_study_summary(
    *,
    config: HybridAblationConfig,
    aggregated_rows: list[dict[str, Any]],
    val_selected_rows: list[dict[str, Any]],
    val_selected_summary_rows: list[dict[str, Any]],
    repo_root: Path,
) -> dict[str, Any]:
    best_test_delta_row = min(val_selected_summary_rows, key=lambda row: float(row["test_mean_mae_delta_mean"]))
    worst_test_delta_row = max(val_selected_summary_rows, key=lambda row: float(row["test_mean_mae_delta_mean"]))
    hybrid_beats_baseline_test_counts = sum(float(row["test_mean_mae_delta"]) < 0.0 for row in val_selected_rows)
    hybrid_beats_baseline_ood_counts = sum(
        np.isfinite(float(row["ood_mean_mae_delta"])) and float(row["ood_mean_mae_delta"]) < 0.0
        for row in val_selected_rows
    )
    total_ood_rows = sum(np.isfinite(float(row["ood_mean_mae_delta"])) for row in val_selected_rows)

    return {
        "baseline_training_config": _relative_to_repo(config.baseline_training_config, repo_root),
        "hybrid_training_config": _relative_to_repo(config.hybrid_training_config, repo_root),
        "output_directory": _relative_to_repo(config.output_directory, repo_root),
        "train_design_counts": config.train_design_counts,
        "subset_seeds": config.subset_seeds,
        "physics_weights": config.physics_weights,
        "best_val_selected_test_delta": {
            "train_design_count": int(best_test_delta_row["train_design_count"]),
            "mean_delta": float(best_test_delta_row["test_mean_mae_delta_mean"]),
        },
        "worst_val_selected_test_delta": {
            "train_design_count": int(worst_test_delta_row["train_design_count"]),
            "mean_delta": float(worst_test_delta_row["test_mean_mae_delta_mean"]),
        },
        "hybrid_beats_baseline_on_test_runs": {
            "count": int(hybrid_beats_baseline_test_counts),
            "total": len(val_selected_rows),
        },
        "hybrid_beats_baseline_on_ood_runs": {
            "count": int(hybrid_beats_baseline_ood_counts),
            "total": int(total_ood_rows),
        },
        "interpretation": (
            "This study compares the baseline data-driven ANN against a validation-selected hybrid model across "
            "randomly selected reduced training-design subsets. Negative deltas mean the hybrid model achieved lower MAE."
        ),
        "artifacts": {
            "per_run_results": "per_run_results.csv",
            "aggregated_results": "aggregated_results.csv",
            "val_selected_per_seed": "val_selected_per_seed.csv",
            "val_selected_summary": "val_selected_summary.csv",
            "test_plot": "test_mean_mae_vs_train_designs.png",
            "test_delta_heatmap": "hybrid_minus_baseline_test_mae.png",
            "val_selected_plot": "val_selected_test_mean_mae.png",
        },
        "aggregated_results_count": len(aggregated_rows),
    }


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key, "")
        if value == "":
            continue
        values.append(float(value))
    return values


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


def _write_accuracy_plot(output_path: Path, rows: list[dict[str, Any]], *, metric_key: str) -> None:
    metric_std_key = f"{metric_key[:-5]}_std" if metric_key.endswith("_mean") else f"{metric_key}_std"
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    baseline_rows = [row for row in rows if row["model_family"] == "baseline"]
    baseline_rows.sort(key=lambda row: int(row["train_design_count"]))
    ax.errorbar(
        [int(row["train_design_count"]) for row in baseline_rows],
        [float(row[metric_key]) for row in baseline_rows],
        yerr=[float(row[metric_std_key]) for row in baseline_rows],
        marker="o",
        linewidth=2.0,
        label="baseline",
    )

    hybrid_rows = [row for row in rows if row["model_family"] == "hybrid"]
    weights = sorted({float(row["physics_weight"]) for row in hybrid_rows})
    cmap = plt.get_cmap("viridis", max(len(weights), 2))
    for index, weight in enumerate(weights):
        subset = [row for row in hybrid_rows if float(row["physics_weight"]) == weight]
        subset.sort(key=lambda row: int(row["train_design_count"]))
        ax.errorbar(
            [int(row["train_design_count"]) for row in subset],
            [float(row[metric_key]) for row in subset],
            yerr=[float(row[metric_std_key]) for row in subset],
            marker="o",
            linewidth=1.8,
            color=cmap(index),
            label=f"hybrid pw={weight:g}",
        )
    ax.set_xlabel("Train designs")
    ax.set_ylabel(metric_key.replace("_", " "))
    ax.set_title(metric_key.replace("_", " ").title())
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_delta_heatmap(output_path: Path, rows: list[dict[str, Any]], *, metric_key: str, title: str) -> None:
    baseline_lookup = {
        int(row["train_design_count"]): float(row[metric_key])
        for row in rows
        if row["model_family"] == "baseline"
    }
    hybrid_rows = [row for row in rows if row["model_family"] == "hybrid"]
    train_counts = sorted({int(row["train_design_count"]) for row in hybrid_rows})
    physics_weights = sorted({float(row["physics_weight"]) for row in hybrid_rows})
    matrix = np.zeros((len(physics_weights), len(train_counts)), dtype=np.float64)
    for weight_index, physics_weight in enumerate(physics_weights):
        for count_index, train_design_count in enumerate(train_counts):
            hybrid_row = next(
                row
                for row in hybrid_rows
                if float(row["physics_weight"]) == physics_weight and int(row["train_design_count"]) == train_design_count
            )
            matrix[weight_index, count_index] = float(hybrid_row[metric_key]) - baseline_lookup[train_design_count]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    vmax = float(np.max(np.abs(matrix))) if np.any(matrix) else 1.0e-6
    image = ax.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(train_counts)), [str(value) for value in train_counts])
    ax.set_yticks(np.arange(len(physics_weights)), [f"{value:g}" for value in physics_weights])
    ax.set_xlabel("Train designs")
    ax.set_ylabel("Physics weight")
    ax.set_title(title)
    for weight_index in range(matrix.shape[0]):
        for count_index in range(matrix.shape[1]):
            ax.text(count_index, weight_index, f"{matrix[weight_index, count_index]:+.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Hybrid - baseline")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_val_selected_plot(output_path: Path, rows: list[dict[str, Any]]) -> None:
    rows = sorted(rows, key=lambda row: int(row["train_design_count"]))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.errorbar(
        [int(row["train_design_count"]) for row in rows],
        [float(row["baseline_test_mean_mae_mean"]) for row in rows],
        yerr=[0.0 for _ in rows],
        marker="o",
        linewidth=2.0,
        label="baseline",
    )
    ax.errorbar(
        [int(row["train_design_count"]) for row in rows],
        [float(row["hybrid_test_mean_mae_mean"]) for row in rows],
        yerr=[float(row["test_mean_mae_delta_std"]) for row in rows],
        marker="o",
        linewidth=2.0,
        label="hybrid (val-selected weight)",
    )
    ax.set_xlabel("Train designs")
    ax.set_ylabel("Test mean MAE")
    ax.set_title("Validation-Selected Hybrid Vs Baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _weight_tag(value: float) -> str:
    return f"{value:.6f}".replace(".", "_")


def _as_float_or_nan(value: Any) -> float:
    if value == "":
        return float("nan")
    return float(value)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
