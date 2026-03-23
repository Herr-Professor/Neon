from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.data_generation.slab_family import evaluate_single_slab_sample
from ai.hybrid.inference import HybridPredictor
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class HybridInverseDesignConfig:
    checkpoint_path: Path
    scalar_dataset_metadata_path: Path
    output_directory: Path
    wavelength: float
    target_metrics: dict[str, float]
    weights: dict[str, float]
    thickness_range: tuple[float, float, int]
    epsilon_real_range: tuple[float, float, int]
    reevaluate_top_k: int
    overwrite_output: bool
    write_vtk: bool


def load_hybrid_inverse_design_config(config_path: Path, repo_root: Path) -> HybridInverseDesignConfig:
    payload = load_json(config_path)
    objective = payload["objective"]
    search_grid = payload["search_grid"]
    return HybridInverseDesignConfig(
        checkpoint_path=resolve_repo_path(repo_root, payload["checkpoint_path"]),
        scalar_dataset_metadata_path=resolve_repo_path(repo_root, payload["scalar_dataset_metadata_path"]),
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
        reevaluate_top_k=int(payload.get("reevaluate_top_k", 5)),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        write_vtk=bool(payload.get("write_vtk", False)),
    )


def run_hybrid_inverse_design(
    config: HybridInverseDesignConfig,
    *,
    repo_root: Path,
    build_dir: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    predictor = HybridPredictor.from_checkpoint(config.checkpoint_path)
    dataset_metadata = load_json(config.scalar_dataset_metadata_path)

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
    prediction_result = predictor.predict_scalars(candidate_features)
    objectives = np.asarray(
        [
            _objective_value(
                prediction_result.scalar_predictions[index],
                predictor.scalar_target_columns,
                config.target_metrics,
                config.weights,
            )
            for index in range(candidate_features.shape[0])
        ],
        dtype=np.float64,
    )

    candidate_rows: list[dict[str, Any]] = []
    for index in range(candidate_features.shape[0]):
        row: dict[str, Any] = {
            "thickness": float(candidate_features[index, 0]),
            "epsilon_real": float(candidate_features[index, 1]),
            "wavelength": config.wavelength,
            "objective": float(objectives[index]),
            "in_training_domain": bool(prediction_result.in_training_domain[index]),
        }
        for target_index, target in enumerate(predictor.scalar_target_columns):
            row[f"predicted_{target}"] = float(prediction_result.scalar_predictions[index, target_index])
        candidate_rows.append(row)

    candidate_rows.sort(key=lambda row: float(row["objective"]))
    write_csv_rows(config.output_directory / "screening_candidates.csv", list(candidate_rows[0].keys()), candidate_rows)

    reevaluated_rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidate_rows[: config.reevaluate_top_k]):
        direct_result = evaluate_single_slab_sample(
            dataset_metadata=dataset_metadata,
            repo_root=repo_root,
            build_dir=build_dir,
            output_directory=config.output_directory / f"direct_eval_{index:02d}",
            thickness=float(candidate["thickness"]),
            epsilon_real=float(candidate["epsilon_real"]),
            wavelength=config.wavelength,
            write_vtk=config.write_vtk,
        )
        reevaluated_row = dict(candidate)
        reevaluated_row["direct_objective"] = _objective_value_from_row(
            direct_result,
            config.target_metrics,
            config.weights,
        )
        for target in predictor.scalar_target_columns:
            reevaluated_row[f"direct_{target}"] = float(direct_result[target])
            reevaluated_row[f"abs_error_{target}"] = abs(float(candidate[f"predicted_{target}"]) - float(direct_result[target]))
        reevaluated_row["direct_summary_path"] = direct_result["slab_summary_path"]
        reevaluated_rows.append(reevaluated_row)

    reevaluated_rows.sort(key=lambda row: float(row["direct_objective"]))
    write_csv_rows(
        config.output_directory / "reevaluated_candidates.csv",
        list(reevaluated_rows[0].keys()),
        reevaluated_rows,
    )

    _write_objective_landscape(
        output_path=config.output_directory / "objective_landscape.png",
        thickness_values=thickness_values,
        epsilon_values=epsilon_values,
        objectives=objectives.reshape(len(thickness_values), len(epsilon_values)),
        reevaluated_rows=reevaluated_rows,
    )

    summary = {
        "checkpoint_path": _relative_to_repo(config.checkpoint_path, repo_root),
        "scalar_dataset_metadata_path": _relative_to_repo(config.scalar_dataset_metadata_path, repo_root),
        "wavelength": config.wavelength,
        "target_metrics": config.target_metrics,
        "weights": config.weights,
        "best_hybrid_candidate": candidate_rows[0],
        "best_direct_candidate": reevaluated_rows[0],
        "notes": [
            "This is a surrogate-guided screening workflow driven by the hybrid scalar head.",
            "Top candidates are still rerun with direct Neon simulations before being treated as meaningful.",
        ],
    }
    write_json(config.output_directory / "inverse_design_summary.json", summary)
    return summary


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


def _objective_value_from_row(row: dict[str, Any], target_metrics: dict[str, float], weights: dict[str, float]) -> float:
    total = 0.0
    for target, target_value in target_metrics.items():
        weight = weights.get(target, 1.0)
        scale = max(abs(target_value), 1.0)
        total += weight * abs(float(row[target]) - target_value) / scale
    return total


def _write_objective_landscape(
    *,
    output_path: Path,
    thickness_values: np.ndarray,
    epsilon_values: np.ndarray,
    objectives: np.ndarray,
    reevaluated_rows: list[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    image = ax.imshow(
        objectives.T,
        origin="lower",
        aspect="auto",
        extent=[
            float(thickness_values.min()),
            float(thickness_values.max()),
            float(epsilon_values.min()),
            float(epsilon_values.max()),
        ],
    )
    fig.colorbar(image, ax=ax, label="Hybrid surrogate objective")
    ax.set_xlabel("Slab thickness")
    ax.set_ylabel("Slab epsilon_real")
    ax.set_title("Hybrid Inverse-Design Landscape")
    ax.scatter(
        [row["thickness"] for row in reevaluated_rows],
        [row["epsilon_real"] for row in reevaluated_rows],
        color="white",
        edgecolor="black",
        s=40,
        label="direct reevaluation",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
