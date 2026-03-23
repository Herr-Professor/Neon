from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.datasets.tabular import TabularDataset, load_tabular_dataset
from ai.ensemble.predictors import EnsemblePredictionResult, EnsembleScalarPredictor
from ai.hybrid.dataset import HybridCenterlineDataset, HybridSplit, load_hybrid_dataset
from ai.hybrid.evaluation import (
    _boundary_summary,
    _field_metrics,
    _merge_splits,
    _residual_summary,
    _source_summary,
)
from ai.training.workflow import compute_regression_metrics
from ai.utils import ensure_directory, load_json, write_csv_rows, write_json


@dataclass(frozen=True)
class EnsembleEvaluationConfig:
    ensemble_manifest_path: Path
    dataset_directory: Path
    output_directory: Path
    evaluate_splits: list[str]
    overwrite_output: bool
    ood_dataset_directory: Path | None


def load_ensemble_evaluation_config(config_path: Path, repo_root: Path) -> EnsembleEvaluationConfig:
    from ai.utils import resolve_repo_path

    payload = load_json(config_path)
    return EnsembleEvaluationConfig(
        ensemble_manifest_path=resolve_repo_path(repo_root, payload["ensemble_manifest_path"]),
        dataset_directory=resolve_repo_path(repo_root, payload["dataset_directory"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        evaluate_splits=list(payload.get("evaluate_splits", ["test"])),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["ood_dataset_directory"])
            if payload.get("ood_dataset_directory")
            else None
        ),
    )


def evaluate_ensemble_from_config(config: EnsembleEvaluationConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    predictor = EnsembleScalarPredictor.from_manifest(config.ensemble_manifest_path)

    summary: dict[str, Any] = {
        "ensemble_manifest_path": _relative_to_repo(config.ensemble_manifest_path, repo_root),
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "model_family": predictor.model_family,
        "model_label": predictor.model_label,
        "target_columns": predictor.target_columns,
        "evaluated_splits": [],
        "ood_probe": None,
    }

    if predictor.model_family == "baseline":
        dataset = load_tabular_dataset(config.dataset_directory, target_columns=predictor.target_columns)
        for split_name in config.evaluate_splits:
            split = dataset.splits[split_name]
            result = predictor.predict(split.features)
            report = _write_baseline_report(
                output_directory=config.output_directory,
                label=split_name,
                target_columns=dataset.target_columns,
                rows=split.rows,
                reference=split.targets,
                prediction=result,
            )
            summary["evaluated_splits"].append(report)
        if config.ood_dataset_directory is not None:
            summary["ood_probe"] = _evaluate_baseline_ood(
                predictor=predictor,
                dataset_directory=config.ood_dataset_directory,
                output_directory=config.output_directory,
                repo_root=repo_root,
            )
    else:
        dataset = load_hybrid_dataset(config.dataset_directory)
        reference_predictor = predictor.members[0]
        for split_name in config.evaluate_splits:
            split = dataset.splits[split_name]
            result = predictor.predict(split.features)
            report = _write_hybrid_report(
                output_directory=config.output_directory,
                label=split_name,
                dataset=dataset,
                split=split,
                prediction=result,
                reference_predictor=reference_predictor,
            )
            summary["evaluated_splits"].append(report)
        if config.ood_dataset_directory is not None:
            ood_dataset = load_hybrid_dataset(config.ood_dataset_directory)
            ood_split = _merge_splits(ood_dataset)
            ood_result = predictor.predict(ood_split.features)
            summary["ood_probe"] = _write_hybrid_report(
                output_directory=config.output_directory,
                label="ood_probe",
                dataset=ood_dataset,
                split=ood_split,
                prediction=ood_result,
                reference_predictor=reference_predictor,
            )

    write_json(config.output_directory / "ensemble_evaluation_summary.json", summary)
    return summary


def _evaluate_baseline_ood(
    *,
    predictor: EnsembleScalarPredictor,
    dataset_directory: Path,
    output_directory: Path,
    repo_root: Path,
) -> dict[str, Any]:
    dataset = load_tabular_dataset(dataset_directory, target_columns=predictor.target_columns)
    split = _merge_tabular_splits(dataset)
    report = _write_baseline_report(
        output_directory=output_directory,
        label="ood_probe",
        target_columns=dataset.target_columns,
        rows=split.rows,
        reference=split.targets,
        prediction=predictor.predict(split.features),
    )
    report["dataset_directory"] = _relative_to_repo(dataset_directory, repo_root)
    return report


def _write_baseline_report(
    *,
    output_directory: Path,
    label: str,
    target_columns: list[str],
    rows: list[dict[str, str]],
    reference: np.ndarray,
    prediction: EnsemblePredictionResult,
) -> dict[str, Any]:
    metrics = compute_regression_metrics(
        reference=reference,
        prediction=prediction.mean_predictions,
        target_columns=target_columns,
    )
    uncertainty = _uncertainty_summary(
        reference=reference,
        prediction=prediction.mean_predictions,
        predictive_std=prediction.std_predictions,
        target_columns=target_columns,
    )
    aggregate_rows = _aggregate_prediction_rows(
        rows=rows,
        target_columns=target_columns,
        reference=reference,
        prediction=prediction,
    )
    member_rows = _member_prediction_rows(
        rows=rows,
        target_columns=target_columns,
        member_predictions=prediction.member_predictions,
    )
    write_csv_rows(output_directory / f"aggregate_predictions_{label}.csv", list(aggregate_rows[0].keys()), aggregate_rows)
    write_csv_rows(output_directory / f"member_predictions_{label}.csv", list(member_rows[0].keys()), member_rows)
    write_json(
        output_directory / f"ensemble_metrics_{label}.json",
        {"scalar_metrics": metrics, "uncertainty": uncertainty},
    )
    _write_uncertainty_plots(
        output_directory=output_directory,
        label=label,
        target_columns=target_columns,
        reference=reference,
        prediction=prediction,
    )
    return {
        "label": label,
        "num_samples": len(rows),
        "metrics_file": f"ensemble_metrics_{label}.json",
        "aggregate_predictions_file": f"aggregate_predictions_{label}.csv",
        "member_predictions_file": f"member_predictions_{label}.csv",
        "scalar_metrics": metrics,
        "uncertainty": uncertainty,
    }


def _write_hybrid_report(
    *,
    output_directory: Path,
    label: str,
    dataset: HybridCenterlineDataset,
    split: HybridSplit,
    prediction: EnsemblePredictionResult,
    reference_predictor: Any,
) -> dict[str, Any]:
    scalar_metrics = compute_regression_metrics(
        reference=split.scalar_targets,
        prediction=prediction.mean_predictions,
        target_columns=dataset.scalar_target_columns,
    )
    uncertainty = _uncertainty_summary(
        reference=split.scalar_targets,
        prediction=prediction.mean_predictions,
        predictive_std=prediction.std_predictions,
        target_columns=dataset.scalar_target_columns,
    )
    field_metrics = _field_metrics(split.field_targets, prediction.mean_field_predictions)
    residual_summary = _residual_summary(
        field_prediction=prediction.mean_field_predictions,
        split=split,
        wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
        dx=dataset.dx,
    )
    boundary_summary = _boundary_summary(
        field_prediction=prediction.mean_field_predictions,
        split=split,
        dataset=dataset,
        predictor=reference_predictor,
    )
    source_summary = _source_summary(
        field_prediction=prediction.mean_field_predictions,
        split=split,
        dataset=dataset,
        predictor=reference_predictor,
    )
    aggregate_rows = _aggregate_prediction_rows(
        rows=split.rows,
        target_columns=dataset.scalar_target_columns,
        reference=split.scalar_targets,
        prediction=prediction,
    )
    member_rows = _member_prediction_rows(
        rows=split.rows,
        target_columns=dataset.scalar_target_columns,
        member_predictions=prediction.member_predictions,
    )
    write_csv_rows(output_directory / f"aggregate_predictions_{label}.csv", list(aggregate_rows[0].keys()), aggregate_rows)
    write_csv_rows(output_directory / f"member_predictions_{label}.csv", list(member_rows[0].keys()), member_rows)
    write_json(
        output_directory / f"ensemble_metrics_{label}.json",
        {
            "scalar_metrics": scalar_metrics,
            "uncertainty": uncertainty,
            "field_metrics": field_metrics,
            "residual": _compact_physics_summary(residual_summary),
            "boundary": _compact_physics_summary(boundary_summary),
            "source": _compact_physics_summary(source_summary),
        },
    )
    _write_uncertainty_plots(
        output_directory=output_directory,
        label=label,
        target_columns=dataset.scalar_target_columns,
        reference=split.scalar_targets,
        prediction=prediction,
    )
    return {
        "label": label,
        "num_samples": len(split.rows),
        "metrics_file": f"ensemble_metrics_{label}.json",
        "aggregate_predictions_file": f"aggregate_predictions_{label}.csv",
        "member_predictions_file": f"member_predictions_{label}.csv",
        "scalar_metrics": scalar_metrics,
        "uncertainty": uncertainty,
        "field_metrics": field_metrics,
        "residual": _compact_physics_summary(residual_summary),
        "boundary": _compact_physics_summary(boundary_summary),
        "source": _compact_physics_summary(source_summary),
    }


def _aggregate_prediction_rows(
    *,
    rows: list[dict[str, str]],
    target_columns: list[str],
    reference: np.ndarray,
    prediction: EnsemblePredictionResult,
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        output_row: dict[str, Any] = dict(row)
        output_row["in_training_domain"] = bool(prediction.in_training_domain[index])
        for column_index, target in enumerate(target_columns):
            output_row[f"reference_{target}"] = float(reference[index, column_index])
            output_row[f"mean_{target}"] = float(prediction.mean_predictions[index, column_index])
            output_row[f"std_{target}"] = float(prediction.std_predictions[index, column_index])
            output_row[f"abs_error_{target}"] = float(
                abs(prediction.mean_predictions[index, column_index] - reference[index, column_index])
            )
        output_rows.append(output_row)
    return output_rows


def _member_prediction_rows(
    *,
    rows: list[dict[str, str]],
    target_columns: list[str],
    member_predictions: np.ndarray,
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for sample_index, row in enumerate(rows):
        output_row: dict[str, Any] = dict(row)
        for member_index in range(member_predictions.shape[0]):
            for column_index, target in enumerate(target_columns):
                output_row[f"member_{member_index:02d}_{target}"] = float(
                    member_predictions[member_index, sample_index, column_index]
                )
        output_rows.append(output_row)
    return output_rows


def _uncertainty_summary(
    *,
    reference: np.ndarray,
    prediction: np.ndarray,
    predictive_std: np.ndarray,
    target_columns: list[str],
) -> dict[str, Any]:
    per_target: dict[str, Any] = {}
    correlations: list[float] = []
    mean_stds: list[float] = []
    for index, target in enumerate(target_columns):
        abs_error = np.abs(prediction[:, index] - reference[:, index])
        uncertainty = predictive_std[:, index]
        correlation = _safe_correlation(abs_error, uncertainty)
        per_target[target] = {
            "mean_predictive_std": float(np.mean(uncertainty)),
            "max_predictive_std": float(np.max(uncertainty)),
            "uncertainty_error_correlation": correlation,
        }
        correlations.append(correlation)
        mean_stds.append(float(np.mean(uncertainty)))
    return {
        "per_target": per_target,
        "overall_mean_predictive_std": float(np.mean(mean_stds)),
        "overall_uncertainty_error_correlation": float(np.mean(correlations)),
    }


def _write_uncertainty_plots(
    *,
    output_directory: Path,
    label: str,
    target_columns: list[str],
    reference: np.ndarray,
    prediction: EnsemblePredictionResult,
) -> None:
    for index, target in enumerate(target_columns):
        abs_error = np.abs(prediction.mean_predictions[:, index] - reference[:, index])
        uncertainty = prediction.std_predictions[:, index]
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        ax.scatter(uncertainty, abs_error, alpha=0.85)
        ax.set_xlabel(f"Predictive std ({target})")
        ax.set_ylabel(f"Absolute error ({target})")
        ax.set_title(f"Uncertainty vs error: {label} / {target}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_directory / f"uncertainty_vs_error_{label}_{target}.png", dpi=160)
        plt.close(fig)


def _compact_physics_summary(summary: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in summary.items():
        if isinstance(value, np.ndarray):
            compact[key] = {
                "mean": float(np.mean(value)),
                "max": float(np.max(value)),
            }
        else:
            compact[key] = float(value) if isinstance(value, (np.floating, float)) else value
    return compact


def _safe_correlation(lhs: np.ndarray, rhs: np.ndarray) -> float:
    if lhs.size == 0 or rhs.size == 0:
        return 0.0
    if np.allclose(lhs, lhs[0]) or np.allclose(rhs, rhs[0]):
        return 0.0
    return float(np.corrcoef(lhs, rhs)[0, 1])


def _merge_tabular_splits(dataset: TabularDataset) -> Any:
    rows: list[dict[str, str]] = []
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for split in dataset.splits.values():
        if split.features.shape[0] == 0:
            continue
        rows.extend(split.rows)
        features.append(split.features)
        targets.append(split.targets)
    return type(
        "MergedTabularSplit",
        (),
        {
            "rows": rows,
            "features": np.concatenate(features, axis=0),
            "targets": np.concatenate(targets, axis=0),
        },
    )()


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
