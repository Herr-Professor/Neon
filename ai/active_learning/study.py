from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.active_learning.workflow import ActiveLearningConfig, run_active_learning_experiment
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class ActiveLearningStudyConfig:
    scalar_dataset_directory: Path
    ood_dataset_directory: Path | None
    output_directory: Path
    overwrite_output: bool
    target_columns: list[str] | None
    initial_selection_seeds: list[int]
    models: list[dict[str, Any]]
    active_learning: dict[str, Any]
    policies: list[str]
    write_vtk: bool


def load_active_learning_study_config(config_path: Path, repo_root: Path) -> ActiveLearningStudyConfig:
    payload = load_json(config_path)
    return ActiveLearningStudyConfig(
        scalar_dataset_directory=resolve_repo_path(repo_root, payload["scalar_dataset_directory"]),
        ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["ood_dataset_directory"])
            if payload.get("ood_dataset_directory")
            else None
        ),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        target_columns=(list(payload["target_columns"]) if payload.get("target_columns") else None),
        initial_selection_seeds=[int(value) for value in payload.get("initial_selection_seeds", [7])],
        models=list(payload["models"]),
        active_learning=dict(payload["active_learning"]),
        policies=list(payload.get("policies", ["random", "uncertainty"])),
        write_vtk=bool(payload.get("write_vtk", False)),
    )


def run_active_learning_study(
    config: ActiveLearningStudyConfig,
    *,
    repo_root: Path,
    build_dir: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    run_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []

    for model in config.models:
        for selection_seed in config.initial_selection_seeds:
            for policy in config.policies:
                experiment_output = (
                    config.output_directory
                    / str(model["model_label"]).replace(" ", "_").lower()
                    / policy
                    / f"seed_{selection_seed:02d}"
                )
                summary = run_active_learning_experiment(
                    ActiveLearningConfig(
                        scalar_dataset_directory=config.scalar_dataset_directory,
                        ood_dataset_directory=config.ood_dataset_directory,
                        output_directory=experiment_output,
                        model_family=str(model["model_family"]),
                        model_label=str(model["model_label"]),
                        base_train_config_path=resolve_repo_path(repo_root, model["base_train_config_path"]),
                        hybrid_dataset_config_path=(
                            resolve_repo_path(repo_root, model["hybrid_dataset_config_path"])
                            if model.get("hybrid_dataset_config_path")
                            else None
                        ),
                        target_columns=config.target_columns,
                        initial_train_designs=int(config.active_learning["initial_train_designs"]),
                        acquire_designs_per_round=int(config.active_learning["acquire_designs_per_round"]),
                        num_rounds=int(config.active_learning["num_rounds"]),
                        acquisition_policy=policy,
                        selection_seed=selection_seed,
                        ensemble_size=int(config.active_learning.get("ensemble_size", 5)),
                        ensemble_seed_start=int(config.active_learning.get("ensemble_seed_start", 7)),
                        ensemble_seed_stride=int(config.active_learning.get("ensemble_seed_stride", 2)),
                        overwrite_output=True,
                        write_vtk=config.write_vtk,
                    ),
                    repo_root=repo_root,
                    build_dir=build_dir,
                )
                for round_row in summary["rounds"]:
                    run_rows.append(
                        {
                            "model_label": str(model["model_label"]),
                            "model_family": str(model["model_family"]),
                            "policy": policy,
                            "selection_seed": selection_seed,
                            **round_row,
                        }
                    )

    write_csv_rows(config.output_directory / "study_runs.csv", list(run_rows[0].keys()), run_rows)
    aggregate_rows = _aggregate_run_rows(run_rows)
    write_csv_rows(config.output_directory / "study_aggregated.csv", list(aggregate_rows[0].keys()), aggregate_rows)
    _write_study_plots(config.output_directory, aggregate_rows, metric_key="test_mean_mae", filename="test_mae_vs_budget.png")
    _write_study_plots(config.output_directory, aggregate_rows, metric_key="ood_mean_mae", filename="ood_mae_vs_budget.png")

    summary = {
        "num_runs": len(
            {
                (row["model_label"], row["policy"], row["selection_seed"])
                for row in run_rows
            }
        ),
        "num_round_rows": len(run_rows),
        "active_vs_passive_gain": _active_vs_passive_gain(aggregate_rows),
        "physics_interaction": _physics_interaction(aggregate_rows),
    }
    write_json(config.output_directory / "study_summary.json", summary)
    return summary


def _aggregate_run_rows(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in run_rows:
        key = (str(row["model_label"]), str(row["policy"]), int(row["labeled_train_designs"]))
        groups.setdefault(key, []).append(row)

    metric_keys = [
        "test_mean_mae",
        "test_mean_rmse",
        "test_mean_relative_error",
        "test_uncertainty_error_correlation",
        "ood_mean_mae",
        "ood_mean_rmse",
        "ood_mean_relative_error",
        "ood_uncertainty_error_correlation",
        "field_mean_complex_mae",
        "residual_predicted_mean",
        "boundary_predicted_mean",
        "source_predicted_mean",
    ]
    rows: list[dict[str, Any]] = []
    for (model_label, policy, labeled_train_designs), values in sorted(groups.items()):
        row: dict[str, Any] = {
            "model_label": model_label,
            "policy": policy,
            "labeled_train_designs": labeled_train_designs,
            "num_seeds": len(values),
        }
        for key in metric_keys:
            row[key] = float(np.mean([float(value[key]) for value in values]))
        rows.append(row)
    return rows


def _write_study_plots(output_directory: Path, rows: list[dict[str, Any]], *, metric_key: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    keys = sorted({(row["model_label"], row["policy"]) for row in rows})
    for model_label, policy in keys:
        subset = [row for row in rows if row["model_label"] == model_label and row["policy"] == policy]
        subset = sorted(subset, key=lambda row: int(row["labeled_train_designs"]))
        ax.plot(
            [int(row["labeled_train_designs"]) for row in subset],
            [float(row[metric_key]) for row in subset],
            marker="o",
            label=f"{model_label} / {policy}",
        )
    ax.set_xlabel("Labeled train designs")
    ax.set_ylabel(metric_key.replace("_", " "))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_directory / filename, dpi=160)
    plt.close(fig)


def _active_vs_passive_gain(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    model_labels = sorted({row["model_label"] for row in rows})
    for model_label in model_labels:
        passive = {int(row["labeled_train_designs"]): row for row in rows if row["model_label"] == model_label and row["policy"] == "random"}
        active = {int(row["labeled_train_designs"]): row for row in rows if row["model_label"] == model_label and row["policy"] == "uncertainty"}
        shared_budgets = sorted(set(passive) & set(active))
        if not shared_budgets:
            continue
        summary[model_label] = {
            "test_mean_mae_gain": float(
                np.mean([float(passive[budget]["test_mean_mae"]) - float(active[budget]["test_mean_mae"]) for budget in shared_budgets])
            ),
            "ood_mean_mae_gain": float(
                np.mean([float(passive[budget]["ood_mean_mae"]) - float(active[budget]["ood_mean_mae"]) for budget in shared_budgets])
            ),
        }
    return summary


def _physics_interaction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gains = _active_vs_passive_gain(rows)
    model_b = gains.get("Model B")
    model_c = gains.get("Model C")
    if model_b is None or model_c is None:
        return {"label": "insufficient_data", "note": "Model B and Model C active-learning runs were not both available."}
    delta = float(model_c["test_mean_mae_gain"] - model_b["test_mean_mae_gain"])
    if delta > 0.005:
        label = "positive"
    elif delta < -0.005:
        label = "negative"
    else:
        label = "neutral"
    return {
        "label": label,
        "model_b_test_gain": model_b["test_mean_mae_gain"],
        "model_c_test_gain": model_c["test_mean_mae_gain"],
        "test_gain_delta_c_minus_b": delta,
        "note": "Positive means the uncertainty-guided policy improved Model C more than Model B on held-out test MAE.",
    }
