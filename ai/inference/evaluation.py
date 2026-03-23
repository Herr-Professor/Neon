from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.datasets.tabular import load_tabular_dataset
from ai.inference.surrogate import SurrogatePredictor
from ai.training.workflow import compute_regression_metrics
from ai.utils import ensure_directory, load_json, read_csv_rows, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class EvaluationConfig:
    checkpoint_path: Path
    dataset_directory: Path
    output_directory: Path
    evaluate_splits: list[str]
    overwrite_output: bool
    ood_dataset_directory: Path | None
    target_columns: list[str] | None


def load_evaluation_config(config_path: Path, repo_root: Path) -> EvaluationConfig:
    payload = load_json(config_path)
    return EvaluationConfig(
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
        target_columns=(list(payload["target_columns"]) if payload.get("target_columns") else None),
    )


def evaluate_from_config(config: EvaluationConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    predictor = SurrogatePredictor.from_checkpoint(config.checkpoint_path)
    dataset = load_tabular_dataset(
        config.dataset_directory,
        target_columns=(config.target_columns or predictor.target_columns),
    )

    summary: dict[str, Any] = {
        "checkpoint_path": _relative_to_repo(config.checkpoint_path, repo_root),
        "dataset_directory": _relative_to_repo(config.dataset_directory, repo_root),
        "evaluated_splits": [],
        "ood_probe": None,
    }

    for split_name in config.evaluate_splits:
        split = dataset.splits[split_name]
        result = predictor.predict(split.features)
        metrics = compute_regression_metrics(
            reference=split.targets,
            prediction=result.predictions,
            target_columns=dataset.target_columns,
        )
        summary["evaluated_splits"].append(
            _write_prediction_report(
                output_directory=config.output_directory,
                label=split_name,
                target_columns=dataset.target_columns,
                rows=split.rows,
                reference=split.targets,
                prediction=result.predictions,
                in_domain=result.in_training_domain,
                metrics=metrics,
            )
        )

    if config.ood_dataset_directory is not None:
        summary["ood_probe"] = _evaluate_ood_dataset(
            predictor=predictor,
            dataset_directory=config.ood_dataset_directory,
            output_directory=config.output_directory,
            repo_root=repo_root,
            target_columns=(config.target_columns or predictor.target_columns),
        )

    write_json(config.output_directory / "evaluation_summary.json", summary)
    return summary


def _evaluate_ood_dataset(
    *,
    predictor: SurrogatePredictor,
    dataset_directory: Path,
    output_directory: Path,
    repo_root: Path,
    target_columns: list[str],
) -> dict[str, Any]:
    metadata = load_json(dataset_directory / "dataset_metadata.json")
    rows = read_csv_rows(dataset_directory / "dataset.csv")
    features = np.asarray(
        [[float(row[column]) for column in metadata["feature_columns"]] for row in rows],
        dtype=np.float64,
    )
    reference = np.asarray(
        [[float(row[column]) for column in target_columns] for row in rows],
        dtype=np.float64,
    )
    result = predictor.predict(features)
    metrics = compute_regression_metrics(
        reference=reference,
        prediction=result.predictions,
        target_columns=list(target_columns),
    )
    report = _write_prediction_report(
        output_directory=output_directory,
        label="ood_probe",
        target_columns=list(target_columns),
        rows=rows,
        reference=reference,
        prediction=result.predictions,
        in_domain=result.in_training_domain,
        metrics=metrics,
    )
    report["dataset_directory"] = _relative_to_repo(dataset_directory, repo_root)
    report["all_samples_in_training_domain"] = bool(np.all(result.in_training_domain))
    if not report["all_samples_in_training_domain"]:
        report["warning"] = (
            "The OOD probe contains samples outside the recorded training-domain bounds. "
            "These predictions are exploratory only and should be checked against direct Neon runs."
        )
    return report


def _write_prediction_report(
    *,
    output_directory: Path,
    label: str,
    target_columns: list[str],
    rows: list[dict[str, str]],
    reference: np.ndarray,
    prediction: np.ndarray,
    in_domain: np.ndarray,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    prediction_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        report_row: dict[str, Any] = dict(row)
        report_row["in_training_domain"] = bool(in_domain[index])
        for column_index, target in enumerate(target_columns):
            report_row[f"reference_{target}"] = float(reference[index, column_index])
            report_row[f"predicted_{target}"] = float(prediction[index, column_index])
            report_row[f"abs_error_{target}"] = float(
                abs(prediction[index, column_index] - reference[index, column_index])
            )
        prediction_rows.append(report_row)

    fieldnames = list(prediction_rows[0].keys()) if prediction_rows else ["in_training_domain"]
    write_csv_rows(output_directory / f"predictions_{label}.csv", fieldnames, prediction_rows)
    write_json(output_directory / f"metrics_{label}.json", metrics)

    for column_index, target in enumerate(target_columns):
        _write_parity_plot(
            output_path=output_directory / f"parity_{label}_{target}.png",
            reference=reference[:, column_index],
            prediction=prediction[:, column_index],
            in_domain=in_domain,
            label=label,
            target=target,
        )

    return {
        "label": label,
        "num_samples": len(rows),
        "metrics_file": f"metrics_{label}.json",
        "predictions_file": f"predictions_{label}.csv",
        "all_samples_in_training_domain": bool(np.all(in_domain)),
    }


def _write_parity_plot(
    *,
    output_path: Path,
    reference: np.ndarray,
    prediction: np.ndarray,
    in_domain: np.ndarray,
    label: str,
    target: str,
) -> None:
    if reference.size == 0:
        return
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
    ax.set_title(f"Parity Plot: {label} / {target}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
