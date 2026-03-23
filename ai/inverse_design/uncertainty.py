from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.data_generation.slab_family import evaluate_single_slab_sample
from ai.ensemble.predictors import EnsembleScalarPredictor
from ai.hybrid.inference import HybridPredictor
from ai.inference.surrogate import SurrogatePredictor
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class UncertaintyInverseDesignConfig:
    ensemble_manifest_path: Path
    dataset_metadata_path: Path
    output_directory: Path
    wavelength: float
    target_metrics: dict[str, float]
    weights: dict[str, float]
    thickness_range: tuple[float, float, int]
    epsilon_real_range: tuple[float, float, int]
    ranking_mode: str
    uncertainty_beta: float
    reevaluate_top_k: int
    overwrite_output: bool
    write_vtk: bool
    single_model_checkpoint_path: Path | None
    single_model_family: str | None


def load_uncertainty_inverse_design_config(config_path: Path, repo_root: Path) -> UncertaintyInverseDesignConfig:
    payload = load_json(config_path)
    objective = payload["objective"]
    search_grid = payload["search_grid"]
    return UncertaintyInverseDesignConfig(
        ensemble_manifest_path=resolve_repo_path(repo_root, payload["ensemble_manifest_path"]),
        dataset_metadata_path=resolve_repo_path(repo_root, payload["dataset_metadata_path"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        wavelength=float(objective["wavelength"]),
        target_metrics={key: float(value) for key, value in objective["targets"].items()},
        weights={key: float(value) for key, value in objective.get("weights", {}).items()},
        thickness_range=(
            float(search_grid["thickness"]["min"]),
            float(search_grid["thickness"]["max"]),
            int(search_grid["thickness"]["count"]),
        ),
        epsilon_real_range=(
            float(search_grid["epsilon_real"]["min"]),
            float(search_grid["epsilon_real"]["max"]),
            int(search_grid["epsilon_real"]["count"]),
        ),
        ranking_mode=str(payload.get("ranking_mode", "conservative")),
        uncertainty_beta=float(payload.get("uncertainty_beta", 1.0)),
        reevaluate_top_k=int(payload.get("reevaluate_top_k", 5)),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        write_vtk=bool(payload.get("write_vtk", False)),
        single_model_checkpoint_path=(
            resolve_repo_path(repo_root, payload["single_model_checkpoint_path"])
            if payload.get("single_model_checkpoint_path")
            else None
        ),
        single_model_family=(str(payload["single_model_family"]) if payload.get("single_model_family") else None),
    )


def run_uncertainty_inverse_design(
    config: UncertaintyInverseDesignConfig,
    *,
    repo_root: Path,
    build_dir: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    predictor = EnsembleScalarPredictor.from_manifest(config.ensemble_manifest_path)
    dataset_metadata = load_json(config.dataset_metadata_path)

    thickness_values = np.linspace(*config.thickness_range)
    epsilon_values = np.linspace(*config.epsilon_real_range)
    candidate_features = np.asarray(
        [
            [thickness, epsilon_real, config.wavelength]
            for thickness in thickness_values
            for epsilon_real in epsilon_values
        ],
        dtype=np.float64,
    )
    ensemble_result = predictor.predict(candidate_features)
    candidate_rows = _candidate_rows(
        features=candidate_features,
        target_columns=predictor.target_columns,
        mean_prediction=ensemble_result.mean_predictions,
        predictive_std=ensemble_result.std_predictions,
        in_training_domain=ensemble_result.in_training_domain,
        target_metrics=config.target_metrics,
        weights=config.weights,
        ranking_mode=config.ranking_mode,
        uncertainty_beta=config.uncertainty_beta,
    )
    candidate_rows.sort(key=lambda row: float(row["ranking_score"]))
    write_csv_rows(
        config.output_directory / "ensemble_screening_candidates.csv",
        list(candidate_rows[0].keys()),
        candidate_rows,
    )
    ensemble_reevaluated = _reevaluate_candidates(
        candidates=candidate_rows[: config.reevaluate_top_k],
        dataset_metadata=dataset_metadata,
        config=config,
        repo_root=repo_root,
        build_dir=build_dir,
        output_directory=config.output_directory / "ensemble_direct_eval",
        target_columns=predictor.target_columns,
    )

    single_model_summary = None
    if config.single_model_checkpoint_path is not None and config.single_model_family is not None:
        single_rows = _single_model_rows(config, candidate_features)
        single_rows.sort(key=lambda row: float(row["ranking_score"]))
        write_csv_rows(
            config.output_directory / "single_model_screening_candidates.csv",
            list(single_rows[0].keys()),
            single_rows,
        )
        single_reevaluated = _reevaluate_candidates(
            candidates=single_rows[: config.reevaluate_top_k],
            dataset_metadata=dataset_metadata,
            config=config,
            repo_root=repo_root,
            build_dir=build_dir,
            output_directory=config.output_directory / "single_model_direct_eval",
            target_columns=predictor.target_columns,
        )
        single_model_summary = {
            "best_surrogate_candidate": single_rows[0],
            "best_direct_candidate": single_reevaluated[0],
        }

    _write_ranking_plot(
        output_path=config.output_directory / "uncertainty_ranking_landscape.png",
        thickness_values=thickness_values,
        epsilon_values=epsilon_values,
        ranking_values=np.asarray([row["ranking_score"] for row in candidate_rows], dtype=np.float64).reshape(
            len(thickness_values),
            len(epsilon_values),
        ),
        reevaluated_rows=ensemble_reevaluated,
    )

    summary = {
        "ranking_mode": config.ranking_mode,
        "uncertainty_beta": config.uncertainty_beta,
        "best_ensemble_candidate": candidate_rows[0],
        "best_ensemble_direct_candidate": ensemble_reevaluated[0],
        "single_model_summary": single_model_summary,
        "notes": [
            "Predictive uncertainty here is ensemble disagreement, not a formal guarantee.",
            "Direct Neon reevaluation remains mandatory for reported inverse-design candidates.",
        ],
    }
    write_json(config.output_directory / "uncertainty_inverse_design_summary.json", summary)
    return summary


def _candidate_rows(
    *,
    features: np.ndarray,
    target_columns: list[str],
    mean_prediction: np.ndarray,
    predictive_std: np.ndarray,
    in_training_domain: np.ndarray,
    target_metrics: dict[str, float],
    weights: dict[str, float],
    ranking_mode: str,
    uncertainty_beta: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(features.shape[0]):
        mean_objective = _objective_value(mean_prediction[index], target_columns, target_metrics, weights)
        uncertainty_objective = _uncertainty_value(
            predictive_std[index], target_columns, target_metrics, weights
        )
        ranking_score = _ranking_score(mean_objective, uncertainty_objective, ranking_mode, uncertainty_beta)
        row: dict[str, Any] = {
            "thickness": float(features[index, 0]),
            "epsilon_real": float(features[index, 1]),
            "wavelength": float(features[index, 2]),
            "mean_objective": float(mean_objective),
            "uncertainty_objective": float(uncertainty_objective),
            "ranking_score": float(ranking_score),
            "in_training_domain": bool(in_training_domain[index]),
        }
        for target_index, target in enumerate(target_columns):
            row[f"mean_{target}"] = float(mean_prediction[index, target_index])
            row[f"std_{target}"] = float(predictive_std[index, target_index])
        rows.append(row)
    return rows


def _single_model_rows(
    config: UncertaintyInverseDesignConfig,
    features: np.ndarray,
) -> list[dict[str, Any]]:
    if config.single_model_family == "baseline":
        predictor = SurrogatePredictor.from_checkpoint(config.single_model_checkpoint_path)
        result = predictor.predict(features)
        prediction = result.predictions
        in_training_domain = result.in_training_domain
        target_columns = predictor.target_columns
    elif config.single_model_family == "hybrid":
        predictor = HybridPredictor.from_checkpoint(config.single_model_checkpoint_path)
        result = predictor.predict_scalars(features)
        prediction = result.scalar_predictions
        in_training_domain = result.in_training_domain
        target_columns = predictor.scalar_target_columns
    else:
        raise ValueError(f"Unsupported single model family: {config.single_model_family}")

    rows: list[dict[str, Any]] = []
    for index in range(features.shape[0]):
        objective = _objective_value(prediction[index], target_columns, config.target_metrics, config.weights)
        row: dict[str, Any] = {
            "thickness": float(features[index, 0]),
            "epsilon_real": float(features[index, 1]),
            "wavelength": float(features[index, 2]),
            "mean_objective": float(objective),
            "uncertainty_objective": 0.0,
            "ranking_score": float(objective),
            "in_training_domain": bool(in_training_domain[index]),
        }
        for target_index, target in enumerate(target_columns):
            row[f"mean_{target}"] = float(prediction[index, target_index])
            row[f"std_{target}"] = 0.0
        rows.append(row)
    return rows


def _reevaluate_candidates(
    *,
    candidates: list[dict[str, Any]],
    dataset_metadata: dict[str, Any],
    config: UncertaintyInverseDesignConfig,
    repo_root: Path,
    build_dir: Path,
    output_directory: Path,
    target_columns: list[str],
) -> list[dict[str, Any]]:
    reevaluated_rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        direct_result = evaluate_single_slab_sample(
            dataset_metadata=dataset_metadata,
            repo_root=repo_root,
            build_dir=build_dir,
            output_directory=output_directory / f"candidate_{index:02d}",
            thickness=float(candidate["thickness"]),
            epsilon_real=float(candidate["epsilon_real"]),
            wavelength=float(candidate["wavelength"]),
            write_vtk=config.write_vtk,
        )
        row = dict(candidate)
        row["direct_objective"] = _objective_value_from_row(direct_result, config.target_metrics, config.weights)
        for target in target_columns:
            row[f"direct_{target}"] = float(direct_result[target])
            row[f"abs_error_{target}"] = abs(float(candidate[f"mean_{target}"]) - float(direct_result[target]))
        reevaluated_rows.append(row)
    reevaluated_rows.sort(key=lambda row: float(row["direct_objective"]))
    write_csv_rows(output_directory.parent / f"{output_directory.name}_reevaluated.csv", list(reevaluated_rows[0].keys()), reevaluated_rows)
    return reevaluated_rows


def _objective_value(
    prediction: np.ndarray,
    target_columns: list[str],
    target_metrics: dict[str, float],
    weights: dict[str, float],
) -> float:
    total = 0.0
    for index, target in enumerate(target_columns):
        if target not in target_metrics:
            continue
        target_value = target_metrics[target]
        weight = weights.get(target, 1.0)
        scale = max(abs(target_value), 1.0)
        total += weight * abs(float(prediction[index]) - target_value) / scale
    return total


def _uncertainty_value(
    predictive_std: np.ndarray,
    target_columns: list[str],
    target_metrics: dict[str, float],
    weights: dict[str, float],
) -> float:
    total = 0.0
    for index, target in enumerate(target_columns):
        if target not in target_metrics:
            continue
        target_value = target_metrics[target]
        weight = weights.get(target, 1.0)
        scale = max(abs(target_value), 1.0)
        total += weight * float(predictive_std[index]) / scale
    return total


def _ranking_score(mean_objective: float, uncertainty_objective: float, ranking_mode: str, beta: float) -> float:
    if ranking_mode == "optimistic":
        return mean_objective - beta * uncertainty_objective
    if ranking_mode == "conservative":
        return mean_objective + beta * uncertainty_objective
    if ranking_mode == "mean":
        return mean_objective
    raise ValueError(f"Unsupported ranking mode: {ranking_mode}")


def _objective_value_from_row(
    row: dict[str, Any],
    target_metrics: dict[str, float],
    weights: dict[str, float],
) -> float:
    total = 0.0
    for target, target_value in target_metrics.items():
        weight = weights.get(target, 1.0)
        scale = max(abs(target_value), 1.0)
        total += weight * abs(float(row[target]) - target_value) / scale
    return total


def _write_ranking_plot(
    *,
    output_path: Path,
    thickness_values: np.ndarray,
    epsilon_values: np.ndarray,
    ranking_values: np.ndarray,
    reevaluated_rows: list[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    image = ax.imshow(
        ranking_values.T,
        origin="lower",
        aspect="auto",
        extent=[
            float(thickness_values.min()),
            float(thickness_values.max()),
            float(epsilon_values.min()),
            float(epsilon_values.max()),
        ],
    )
    fig.colorbar(image, ax=ax, label="Ranking score")
    ax.scatter(
        [row["thickness"] for row in reevaluated_rows],
        [row["epsilon_real"] for row in reevaluated_rows],
        color="white",
        edgecolor="black",
        s=40,
        label="direct reevaluation",
    )
    ax.set_xlabel("Slab thickness")
    ax.set_ylabel("Slab epsilon_real")
    ax.set_title("Uncertainty-aware inverse-design landscape")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
