from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.hybrid.dataset import (
    HybridSplit,
    build_boundary_region_mask,
    build_source_region_mask,
    load_hybrid_dataset,
    source_x_position,
)
from ai.hybrid.inference import HybridPredictor
from ai.operators.helmholtz_1d import discrete_centerline_residual_numpy, residual_statistics_numpy
from ai.physics_losses.helmholtz import boundary_wave_statistics_numpy, source_consistency_statistics_numpy
from ai.inference.surrogate import SurrogatePredictor
from ai.training.workflow import compute_regression_metrics
from ai.utils import ensure_directory, load_json, write_csv_rows, write_json


@dataclass(frozen=True)
class HybridEvaluationConfig:
    checkpoint_path: Path
    dataset_directory: Path
    output_directory: Path
    evaluate_splits: list[str]
    overwrite_output: bool
    ood_dataset_directory: Path | None
    baseline_checkpoint_path: Path | None
    baseline_dataset_directory: Path | None
    baseline_ood_dataset_directory: Path | None


def load_hybrid_evaluation_config(config_path: Path, repo_root: Path) -> HybridEvaluationConfig:
    payload = load_json(config_path)
    from ai.utils import resolve_repo_path

    return HybridEvaluationConfig(
        checkpoint_path=resolve_repo_path(repo_root, payload["checkpoint_path"]),
        dataset_directory=resolve_repo_path(repo_root, payload["dataset_directory"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        evaluate_splits=list(payload.get("evaluate_splits", ["test"])),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["ood_dataset_directory"])
            if payload.get("ood_dataset_directory")
            else None
        ),
        baseline_checkpoint_path=(
            resolve_repo_path(repo_root, payload["baseline_checkpoint_path"])
            if payload.get("baseline_checkpoint_path")
            else None
        ),
        baseline_dataset_directory=(
            resolve_repo_path(repo_root, payload["baseline_dataset_directory"])
            if payload.get("baseline_dataset_directory")
            else None
        ),
        baseline_ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["baseline_ood_dataset_directory"])
            if payload.get("baseline_ood_dataset_directory")
            else None
        ),
    )


def evaluate_hybrid_from_config(config: HybridEvaluationConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    dataset = load_hybrid_dataset(config.dataset_directory)
    predictor = HybridPredictor.from_checkpoint(config.checkpoint_path)
    baseline_predictor = (
        SurrogatePredictor.from_checkpoint(config.baseline_checkpoint_path)
        if config.baseline_checkpoint_path is not None
        else None
    )

    summary: dict[str, Any] = {
        "checkpoint_path": _relative_to_repo(config.checkpoint_path, repo_root),
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "evaluated_splits": [],
        "ood_probe": None,
        "baseline_comparison": [],
    }

    for split_name in config.evaluate_splits:
        split = dataset.splits[split_name]
        result = predictor.predict_full(split.features)
        hybrid_scalar_metrics = compute_regression_metrics(
            reference=split.scalar_targets,
            prediction=result.scalar_predictions,
            target_columns=dataset.scalar_target_columns,
        )
        field_metrics = _field_metrics(split.field_targets, result.field_predictions)
        residual_summary = _residual_summary(
            field_prediction=result.field_predictions,
            split=split,
            wavelengths=split.features[:, dataset.feature_columns.index("wavelength")],
            dx=dataset.dx,
        )
        boundary_summary = _boundary_summary(
            field_prediction=result.field_predictions,
            split=split,
            dataset=dataset,
            predictor=predictor,
        )
        source_summary = _source_summary(
            field_prediction=result.field_predictions,
            split=split,
            dataset=dataset,
            predictor=predictor,
        )
        report = _write_split_outputs(
            output_directory=config.output_directory,
            label=split_name,
            dataset=dataset,
            split=split,
            scalar_prediction=result.scalar_predictions,
            field_prediction=result.field_predictions,
            in_domain=result.in_training_domain,
            scalar_metrics=hybrid_scalar_metrics,
            field_metrics=field_metrics,
            residual_summary=residual_summary,
            boundary_summary=boundary_summary,
            source_summary=source_summary,
        )
        summary["evaluated_splits"].append(report)

        if baseline_predictor is not None:
            baseline_prediction = baseline_predictor.predict(split.features)
            baseline_metrics = compute_regression_metrics(
                reference=split.scalar_targets,
                prediction=baseline_prediction.predictions,
                target_columns=dataset.scalar_target_columns,
            )
            comparison_row = {
                "label": split_name,
                "baseline_mean_mae": baseline_metrics["overall"]["mean_mae"],
                "hybrid_mean_mae": hybrid_scalar_metrics["overall"]["mean_mae"],
                "baseline_mean_rmse": baseline_metrics["overall"]["mean_rmse"],
                "hybrid_mean_rmse": hybrid_scalar_metrics["overall"]["mean_rmse"],
            }
            summary["baseline_comparison"].append(comparison_row)

    if config.ood_dataset_directory is not None:
        ood_dataset = load_hybrid_dataset(config.ood_dataset_directory)
        ood_split = _merge_splits(ood_dataset)
        ood_result = predictor.predict_full(ood_split.features)
        ood_metrics = compute_regression_metrics(
            reference=ood_split.scalar_targets,
            prediction=ood_result.scalar_predictions,
            target_columns=ood_dataset.scalar_target_columns,
        )
        ood_report = _write_split_outputs(
            output_directory=config.output_directory,
            label="ood_probe",
            dataset=ood_dataset,
            split=ood_split,
            scalar_prediction=ood_result.scalar_predictions,
            field_prediction=ood_result.field_predictions,
            in_domain=ood_result.in_training_domain,
            scalar_metrics=ood_metrics,
            field_metrics=_field_metrics(ood_split.field_targets, ood_result.field_predictions),
            residual_summary=_residual_summary(
                field_prediction=ood_result.field_predictions,
                split=ood_split,
                wavelengths=ood_split.features[:, ood_dataset.feature_columns.index("wavelength")],
                dx=ood_dataset.dx,
            ),
            boundary_summary=_boundary_summary(
                field_prediction=ood_result.field_predictions,
                split=ood_split,
                dataset=ood_dataset,
                predictor=predictor,
            ),
            source_summary=_source_summary(
                field_prediction=ood_result.field_predictions,
                split=ood_split,
                dataset=ood_dataset,
                predictor=predictor,
            ),
        )
        ood_report["all_samples_in_training_domain"] = bool(np.all(ood_result.in_training_domain))
        if not ood_report["all_samples_in_training_domain"]:
            ood_report["warning"] = (
                "The hybrid OOD probe contains samples outside the recorded training-domain bounds. "
                "These predictions remain exploratory and should be checked against direct Neon runs."
            )
        summary["ood_probe"] = ood_report

        if baseline_predictor is not None:
            baseline_ood_prediction = baseline_predictor.predict(ood_split.features)
            baseline_ood_metrics = compute_regression_metrics(
                reference=ood_split.scalar_targets,
                prediction=baseline_ood_prediction.predictions,
                target_columns=ood_dataset.scalar_target_columns,
            )
            summary["baseline_comparison"].append(
                {
                    "label": "ood_probe",
                    "baseline_mean_mae": baseline_ood_metrics["overall"]["mean_mae"],
                    "hybrid_mean_mae": ood_metrics["overall"]["mean_mae"],
                    "baseline_mean_rmse": baseline_ood_metrics["overall"]["mean_rmse"],
                    "hybrid_mean_rmse": ood_metrics["overall"]["mean_rmse"],
                }
            )

    if summary["baseline_comparison"]:
        write_csv_rows(
            config.output_directory / "baseline_hybrid_comparison.csv",
            list(summary["baseline_comparison"][0].keys()),
            summary["baseline_comparison"],
        )
        _write_baseline_comparison_plot(
            config.output_directory / "baseline_hybrid_comparison.png",
            summary["baseline_comparison"],
        )

    write_json(config.output_directory / "evaluation_summary.json", summary)
    return summary


def _merge_splits(dataset: Any) -> HybridSplit:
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


def _write_split_outputs(
    *,
    output_directory: Path,
    label: str,
    dataset: Any,
    split: HybridSplit,
    scalar_prediction: np.ndarray,
    field_prediction: np.ndarray,
    in_domain: np.ndarray,
    scalar_metrics: dict[str, Any],
    field_metrics: dict[str, float],
    residual_summary: dict[str, Any],
    boundary_summary: dict[str, Any],
    source_summary: dict[str, Any],
) -> dict[str, Any]:
    scalar_rows: list[dict[str, Any]] = []
    physics_rows: list[dict[str, Any]] = []
    for index, row in enumerate(split.rows):
        scalar_row = dict(row)
        scalar_row["in_training_domain"] = bool(in_domain[index])
        for column_index, target in enumerate(dataset.scalar_target_columns):
            scalar_row[f"reference_{target}"] = float(split.scalar_targets[index, column_index])
            scalar_row[f"predicted_{target}"] = float(scalar_prediction[index, column_index])
            scalar_row[f"abs_error_{target}"] = float(
                abs(scalar_prediction[index, column_index] - split.scalar_targets[index, column_index])
            )
        scalar_rows.append(scalar_row)
        physics_rows.append(
            {
                "design_id": row["design_id"],
                "split": row["split"],
                "wavelength": row["wavelength"],
                "reference_residual_mean": float(split.reference_residual_mean[index]),
                "reference_residual_max": float(split.reference_residual_max[index]),
                "predicted_residual_mean": float(residual_summary["sample_mean"][index]),
                "predicted_residual_max": float(residual_summary["sample_max"][index]),
                "reference_boundary_mean": float(boundary_summary["reference_sample_mean"][index]),
                "reference_boundary_max": float(boundary_summary["reference_sample_max"][index]),
                "predicted_boundary_mean": float(boundary_summary["predicted_sample_mean"][index]),
                "predicted_boundary_max": float(boundary_summary["predicted_sample_max"][index]),
                "reference_source_mean": float(source_summary["reference_sample_mean"][index]),
                "reference_source_max": float(source_summary["reference_sample_max"][index]),
                "predicted_source_mean": float(source_summary["predicted_sample_mean"][index]),
                "predicted_source_max": float(source_summary["predicted_sample_max"][index]),
            }
        )

    write_csv_rows(output_directory / f"scalar_predictions_{label}.csv", list(scalar_rows[0].keys()), scalar_rows)
    write_csv_rows(output_directory / f"physics_statistics_{label}.csv", list(physics_rows[0].keys()), physics_rows)
    write_csv_rows(output_directory / f"residual_statistics_{label}.csv", list(physics_rows[0].keys()), physics_rows)
    write_json(
        output_directory / f"metrics_{label}.json",
        {
            "scalar_metrics": scalar_metrics,
            "field_metrics": field_metrics,
            "predicted_residual": {
                "mean": residual_summary["global_mean"],
                "max": residual_summary["global_max"],
            },
            "reference_residual": {
                "mean": float(np.mean(split.reference_residual_mean)),
                "max": float(np.max(split.reference_residual_max)),
            },
            "predicted_boundary": {
                "mean": boundary_summary["predicted_global_mean"],
                "max": boundary_summary["predicted_global_max"],
            },
            "reference_boundary": {
                "mean": boundary_summary["reference_global_mean"],
                "max": boundary_summary["reference_global_max"],
            },
            "predicted_source": {
                "mean": source_summary["predicted_global_mean"],
                "max": source_summary["predicted_global_max"],
            },
            "reference_source": {
                "mean": source_summary["reference_global_mean"],
                "max": source_summary["reference_global_max"],
            },
        },
    )

    for target_index, target in enumerate(dataset.scalar_target_columns):
        _write_parity_plot(
            output_path=output_directory / f"parity_{label}_{target}.png",
            reference=split.scalar_targets[:, target_index],
            prediction=scalar_prediction[:, target_index],
            in_domain=in_domain,
            target=target,
            label=label,
        )

    _write_residual_histogram(output_directory / f"residual_histogram_{label}.png", residual_summary["sample_mean"], label)
    _write_field_examples(
        output_directory=output_directory,
        label=label,
        x_positions=dataset.x_positions,
        split=split,
        field_prediction=field_prediction,
    )

    return {
        "label": label,
        "num_samples": len(split.rows),
        "metrics_file": f"metrics_{label}.json",
        "predictions_file": f"scalar_predictions_{label}.csv",
        "physics_file": f"physics_statistics_{label}.csv",
        "residual_file": f"residual_statistics_{label}.csv",
        "all_samples_in_training_domain": bool(np.all(in_domain)),
    }


def _field_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    complex_error = np.sqrt(np.sum((prediction - reference) ** 2, axis=-1))
    reference_intensity = np.sum(reference**2, axis=-1)
    prediction_intensity = np.sum(prediction**2, axis=-1)
    intensity_error = prediction_intensity - reference_intensity
    return {
        "mean_complex_mae": float(np.mean(complex_error)),
        "mean_complex_rmse": float(np.sqrt(np.mean(complex_error**2))),
        "mean_intensity_mae": float(np.mean(np.abs(intensity_error))),
        "mean_intensity_rmse": float(np.sqrt(np.mean(intensity_error**2))),
    }


def _residual_summary(
    *,
    field_prediction: np.ndarray,
    split: HybridSplit,
    wavelengths: np.ndarray,
    dx: float,
) -> dict[str, Any]:
    residual = discrete_centerline_residual_numpy(field_prediction, split.epsilon_profile, wavelengths, dx)
    return residual_statistics_numpy(residual, split.physics_mask)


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
        "predicted_sample_mean": predicted["sample_mean"],
        "predicted_sample_max": predicted["sample_max"],
        "predicted_global_mean": predicted["global_mean"],
        "predicted_global_max": predicted["global_max"],
        "reference_sample_mean": reference["sample_mean"],
        "reference_sample_max": reference["sample_max"],
        "reference_global_mean": reference["global_mean"],
        "reference_global_max": reference["global_max"],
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
        "predicted_sample_mean": predicted["sample_mean"],
        "predicted_sample_max": predicted["sample_max"],
        "predicted_global_mean": predicted["global_mean"],
        "predicted_global_max": predicted["global_max"],
        "reference_sample_mean": reference["sample_mean"],
        "reference_sample_max": reference["sample_max"],
        "reference_global_mean": reference["global_mean"],
        "reference_global_max": reference["global_max"],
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


def _write_parity_plot(
    output_path: Path,
    reference: np.ndarray,
    prediction: np.ndarray,
    in_domain: np.ndarray,
    target: str,
    label: str,
) -> None:
    lower = float(min(reference.min(), prediction.min()))
    upper = float(max(reference.max(), prediction.max()))
    padding = 0.05 * max(upper - lower, 1.0e-6)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.scatter(reference[in_domain], prediction[in_domain], label="in-domain", alpha=0.8)
    if np.any(~in_domain):
        ax.scatter(reference[~in_domain], prediction[~in_domain], label="out-of-domain", alpha=0.8)
    ax.plot([lower - padding, upper + padding], [lower - padding, upper + padding], "k--", linewidth=1.0)
    ax.set_xlabel(f"Reference {target}")
    ax.set_ylabel(f"Predicted {target}")
    ax.set_title(f"Hybrid Parity: {label} / {target}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_residual_histogram(output_path: Path, values: list[float], label: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.hist(values, bins=min(12, max(len(values), 3)))
    ax.set_xlabel("Predicted residual mean")
    ax.set_ylabel("Count")
    ax.set_title(f"Residual Statistics: {label}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_field_examples(
    *,
    output_directory: Path,
    label: str,
    x_positions: np.ndarray,
    split: HybridSplit,
    field_prediction: np.ndarray,
) -> None:
    for index in range(min(3, field_prediction.shape[0])):
        reference = split.field_targets[index]
        prediction = field_prediction[index]
        reference_intensity = np.sum(reference**2, axis=-1)
        prediction_intensity = np.sum(prediction**2, axis=-1)
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.5), sharex=True)
        axes[0].plot(x_positions, reference[:, 0], label="reference")
        axes[0].plot(x_positions, prediction[:, 0], "--", label="predicted")
        axes[0].set_ylabel("Real")
        axes[0].legend()
        axes[1].plot(x_positions, reference[:, 1], label="reference")
        axes[1].plot(x_positions, prediction[:, 1], "--", label="predicted")
        axes[1].set_ylabel("Imag")
        axes[2].plot(x_positions, reference_intensity, label="reference")
        axes[2].plot(x_positions, prediction_intensity, "--", label="predicted")
        axes[2].set_ylabel("Intensity")
        axes[2].set_xlabel("x")
        fig.suptitle(f"Hybrid Centerline Example: {label} / {split.rows[index]['design_id']}")
        fig.tight_layout()
        fig.savefig(output_directory / f"field_example_{label}_{index:02d}.png", dpi=160)
        plt.close(fig)


def _write_baseline_comparison_plot(output_path: Path, comparison_rows: list[dict[str, Any]]) -> None:
    labels = [row["label"] for row in comparison_rows]
    baseline = [row["baseline_mean_mae"] for row in comparison_rows]
    hybrid = [row["hybrid_mean_mae"] for row in comparison_rows]
    x_positions = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(x_positions - 0.15, baseline, width=0.3, label="data-driven ANN")
    ax.bar(x_positions + 0.15, hybrid, width=0.3, label="hybrid ANN")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean MAE")
    ax.set_title("Scalar Test Error Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
