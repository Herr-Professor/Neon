from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.data_generation.slab_family import evaluate_single_slab_sample
from ai.datasets.tabular import load_tabular_dataset
from ai.ensemble.evaluation import EnsembleEvaluationConfig, evaluate_ensemble_from_config
from ai.ensemble.predictors import EnsembleScalarPredictor
from ai.ensemble.workflow import EnsembleTrainingConfig, train_ensemble_from_config
from ai.hybrid.dataset import load_hybrid_prep_config, prepare_hybrid_centerline_dataset
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class ActiveLearningConfig:
    scalar_dataset_directory: Path
    ood_dataset_directory: Path | None
    output_directory: Path
    model_family: str
    model_label: str
    base_train_config_path: Path
    hybrid_dataset_config_path: Path | None
    target_columns: list[str] | None
    initial_train_designs: int
    acquire_designs_per_round: int
    num_rounds: int
    acquisition_policy: str
    selection_seed: int
    ensemble_size: int
    ensemble_seed_start: int
    ensemble_seed_stride: int
    overwrite_output: bool
    write_vtk: bool


def load_active_learning_config(config_path: Path, repo_root: Path) -> ActiveLearningConfig:
    payload = load_json(config_path)
    active = payload["active_learning"]
    return ActiveLearningConfig(
        scalar_dataset_directory=resolve_repo_path(repo_root, payload["scalar_dataset_directory"]),
        ood_dataset_directory=(
            resolve_repo_path(repo_root, payload["ood_dataset_directory"])
            if payload.get("ood_dataset_directory")
            else None
        ),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        model_family=str(payload["model_family"]),
        model_label=str(payload.get("model_label", payload["model_family"])),
        base_train_config_path=resolve_repo_path(repo_root, payload["base_train_config_path"]),
        hybrid_dataset_config_path=(
            resolve_repo_path(repo_root, payload["hybrid_dataset_config_path"])
            if payload.get("hybrid_dataset_config_path")
            else None
        ),
        target_columns=(list(payload["target_columns"]) if payload.get("target_columns") else None),
        initial_train_designs=int(active["initial_train_designs"]),
        acquire_designs_per_round=int(active["acquire_designs_per_round"]),
        num_rounds=int(active["num_rounds"]),
        acquisition_policy=str(active["acquisition_policy"]),
        selection_seed=int(active.get("selection_seed", 7)),
        ensemble_size=int(active.get("ensemble_size", 5)),
        ensemble_seed_start=int(active.get("ensemble_seed_start", 7)),
        ensemble_seed_stride=int(active.get("ensemble_seed_stride", 2)),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        write_vtk=bool(payload.get("write_vtk", False)),
    )


def run_active_learning_experiment(
    config: ActiveLearningConfig,
    *,
    repo_root: Path,
    build_dir: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    full_dataset = load_tabular_dataset(config.scalar_dataset_directory, target_columns=config.target_columns)
    full_metadata = load_json(config.scalar_dataset_directory / "dataset_metadata.json")
    design_catalog = _design_catalog(full_dataset)
    train_design_ids = sorted([design_id for design_id, row in design_catalog.items() if row["split"] == "train"])
    if config.initial_train_designs <= 0 or config.initial_train_designs > len(train_design_ids):
        raise ValueError("initial_train_designs must be between 1 and the number of available train designs.")

    rng = np.random.default_rng(config.selection_seed)
    selected_train_designs = sorted(
        rng.choice(np.asarray(train_design_ids, dtype=object), size=config.initial_train_designs, replace=False).tolist()
    )
    oracle_cache: dict[str, list[dict[str, Any]]] = {}
    fixed_holdout_rows = [dict(row) for split_name in ["val", "test"] for row in full_dataset.splits[split_name].rows]
    wavelengths = list(full_metadata["parameter_domain"]["wavelength"]["values"])
    ood_dataset_directory = config.ood_dataset_directory
    if config.model_family == "hybrid" and ood_dataset_directory is not None:
        ood_dataset_directory = _prepare_hybrid_ood_dataset(
            config=config,
            repo_root=repo_root,
            scalar_ood_directory=ood_dataset_directory,
        )

    round_rows: list[dict[str, Any]] = []
    acquisition_rows: list[dict[str, Any]] = []
    for round_index in range(config.num_rounds + 1):
        round_directory = config.output_directory / f"round_{round_index:02d}"
        scalar_round_dataset = round_directory / "scalar_dataset"
        selected_train_rows = _materialize_train_rows(
            repo_root=repo_root,
            build_dir=build_dir,
            full_metadata=full_metadata,
            design_catalog=design_catalog,
            selected_design_ids=selected_train_designs,
            wavelengths=wavelengths,
            cache=oracle_cache,
            output_directory=round_directory / "oracle_cache",
            write_vtk=config.write_vtk,
        )
        subset_rows = selected_train_rows + fixed_holdout_rows
        _write_subset_scalar_dataset(
            output_directory=scalar_round_dataset,
            rows=subset_rows,
            full_metadata=full_metadata,
            target_columns=(config.target_columns or list(full_dataset.target_columns)),
            design_catalog=design_catalog,
            train_design_ids=selected_train_designs,
            repo_root=repo_root,
        )

        train_dataset_directory = scalar_round_dataset
        if config.model_family == "hybrid":
            train_dataset_directory = _prepare_round_hybrid_dataset(
                config=config,
                repo_root=repo_root,
                scalar_dataset_directory=scalar_round_dataset,
                round_directory=round_directory,
            )

        manifest = train_ensemble_from_config(
            EnsembleTrainingConfig(
                model_family=config.model_family,
                model_label=config.model_label,
                base_config_path=_write_round_train_config(
                    config=config,
                    repo_root=repo_root,
                    train_dataset_directory=train_dataset_directory,
                    round_directory=round_directory,
                ),
                output_directory=round_directory / "ensemble",
                member_seeds=[
                    config.ensemble_seed_start + config.ensemble_seed_stride * member_index
                    for member_index in range(config.ensemble_size)
                ],
                overwrite_output=True,
                target_columns=(config.target_columns if config.model_family == "baseline" else None),
            ),
            repo_root,
        )
        evaluation_summary = evaluate_ensemble_from_config(
            EnsembleEvaluationConfig(
                ensemble_manifest_path=Path(manifest["output_directory"]) / "ensemble_manifest.json",
                dataset_directory=train_dataset_directory,
                output_directory=round_directory / "ensemble_eval",
                evaluate_splits=["test"],
                overwrite_output=True,
                ood_dataset_directory=ood_dataset_directory,
            ),
            repo_root,
        )

        round_row = _round_summary_row(
            config=config,
            round_index=round_index,
            selected_train_designs=selected_train_designs,
            evaluation_summary=evaluation_summary,
        )
        round_rows.append(round_row)

        remaining_design_ids = sorted(set(train_design_ids) - set(selected_train_designs))
        if round_index >= config.num_rounds or not remaining_design_ids:
            continue

        acquired_designs, scores = _acquire_designs(
            config=config,
            repo_root=repo_root,
            full_dataset=full_dataset,
            remaining_design_ids=remaining_design_ids,
            ensemble_manifest_path=Path(manifest["output_directory"]) / "ensemble_manifest.json",
            rng=rng,
        )
        for design_id in acquired_designs:
            acquisition_rows.append(
                {
                    "round_index": round_index + 1,
                    "design_id": design_id,
                    "policy": config.acquisition_policy,
                    "score": float(scores.get(design_id, 0.0)),
                }
            )
        selected_train_designs = sorted(selected_train_designs + acquired_designs)

    write_csv_rows(config.output_directory / "active_learning_rounds.csv", list(round_rows[0].keys()), round_rows)
    if acquisition_rows:
        write_csv_rows(
            config.output_directory / "active_learning_acquisitions.csv",
            list(acquisition_rows[0].keys()),
            acquisition_rows,
        )
    _write_round_plots(config.output_directory, round_rows, config.model_label, config.acquisition_policy)
    summary = {
        "model_family": config.model_family,
        "model_label": config.model_label,
        "acquisition_policy": config.acquisition_policy,
        "selection_seed": config.selection_seed,
        "rounds": round_rows,
        "target_columns": list(config.target_columns or full_dataset.target_columns),
    }
    write_json(config.output_directory / "active_learning_summary.json", summary)
    return summary


def _prepare_round_hybrid_dataset(
    *,
    config: ActiveLearningConfig,
    repo_root: Path,
    scalar_dataset_directory: Path,
    round_directory: Path,
) -> Path:
    if config.hybrid_dataset_config_path is None:
        raise ValueError("hybrid_dataset_config_path is required for hybrid active-learning runs.")
    prep_payload = load_json(config.hybrid_dataset_config_path)
    prep_payload["scalar_dataset_directory"] = scalar_dataset_directory.resolve().as_posix()
    prep_payload["output_directory"] = (round_directory / "hybrid_dataset").resolve().as_posix()
    if config.target_columns is not None:
        prep_payload["scalar_target_columns"] = list(config.target_columns)
    prep_path = round_directory / "hybrid_dataset_config.json"
    write_json(prep_path, prep_payload)
    prep_config = load_hybrid_prep_config(prep_path, repo_root)
    prepare_hybrid_centerline_dataset(prep_config, repo_root)
    return resolve_repo_path(repo_root, prep_payload["output_directory"])


def _prepare_hybrid_ood_dataset(
    *,
    config: ActiveLearningConfig,
    repo_root: Path,
    scalar_ood_directory: Path,
) -> Path:
    if config.hybrid_dataset_config_path is None:
        raise ValueError("hybrid_dataset_config_path is required for hybrid OOD evaluation.")
    output_directory = config.output_directory / "ood_hybrid_dataset"
    if output_directory.exists():
        return output_directory
    prep_payload = load_json(config.hybrid_dataset_config_path)
    prep_payload["scalar_dataset_directory"] = scalar_ood_directory.resolve().as_posix()
    prep_payload["output_directory"] = output_directory.resolve().as_posix()
    prep_payload["overwrite_output"] = True
    if config.target_columns is not None:
        prep_payload["scalar_target_columns"] = list(config.target_columns)
    prep_path = config.output_directory / "ood_hybrid_dataset_config.json"
    write_json(prep_path, prep_payload)
    prep_config = load_hybrid_prep_config(prep_path, repo_root)
    prepare_hybrid_centerline_dataset(prep_config, repo_root)
    return output_directory


def _write_round_train_config(
    *,
    config: ActiveLearningConfig,
    repo_root: Path,
    train_dataset_directory: Path,
    round_directory: Path,
) -> Path:
    payload = load_json(config.base_train_config_path)
    payload["dataset_directory"] = train_dataset_directory.resolve().as_posix()
    config_path = round_directory / "round_train_config.json"
    write_json(config_path, payload)
    return config_path


def _design_catalog(full_dataset: Any) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for split in full_dataset.splits.values():
        for row in split.rows:
            if row["design_id"] in catalog:
                continue
            catalog[row["design_id"]] = {
                "design_id": row["design_id"],
                "split": row["split"],
                "thickness": float(row["thickness"]),
                "epsilon_real": float(row["epsilon_real"]),
                "epsilon_imag": float(row.get("epsilon_imag", 0.0)),
            }
    return catalog


def _materialize_train_rows(
    *,
    repo_root: Path,
    build_dir: Path,
    full_metadata: dict[str, Any],
    design_catalog: dict[str, dict[str, Any]],
    selected_design_ids: list[str],
    wavelengths: list[float],
    cache: dict[str, list[dict[str, Any]]],
    output_directory: Path,
    write_vtk: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for design_id in selected_design_ids:
        if design_id not in cache:
            design = design_catalog[design_id]
            design_rows: list[dict[str, Any]] = []
            for wavelength in wavelengths:
                sample = evaluate_single_slab_sample(
                    dataset_metadata=full_metadata,
                    repo_root=repo_root,
                    build_dir=build_dir,
                    output_directory=output_directory / design_id / f"lambda_{wavelength:.6f}".replace(".", "_"),
                    thickness=float(design["thickness"]),
                    epsilon_real=float(design["epsilon_real"]),
                    epsilon_imag=float(design["epsilon_imag"]),
                    wavelength=float(wavelength),
                    design_id=design_id,
                    split="train",
                    write_vtk=write_vtk,
                )
                design_rows.append(sample)
            cache[design_id] = design_rows
        rows.extend(copy.deepcopy(cache[design_id]))
    return rows


def _write_subset_scalar_dataset(
    *,
    output_directory: Path,
    rows: list[dict[str, Any]],
    full_metadata: dict[str, Any],
    target_columns: list[str],
    design_catalog: dict[str, dict[str, Any]],
    train_design_ids: list[str],
    repo_root: Path,
) -> None:
    ensure_directory(output_directory, overwrite=True)
    fieldnames = list(rows[0].keys())
    write_csv_rows(output_directory / "dataset.csv", fieldnames, rows)

    design_rows = []
    selected_designs = {design_id: design_catalog[design_id] for design_id in train_design_ids}
    for design in design_catalog.values():
        if design["split"] in {"val", "test"} or design["design_id"] in selected_designs:
            design_rows.append(
                {
                    "design_id": design["design_id"],
                    "split": "train" if design["design_id"] in selected_designs else design["split"],
                    "thickness": design["thickness"],
                    "epsilon_real": design["epsilon_real"],
                    "epsilon_imag": design["epsilon_imag"],
                }
            )
    write_csv_rows(
        output_directory / "designs.csv",
        ["design_id", "split", "thickness", "epsilon_real", "epsilon_imag"],
        design_rows,
    )

    source_reference_cases = resolve_repo_path(repo_root, full_metadata["output_directory"]) / "reference_cases.csv"
    if source_reference_cases.exists():
        (output_directory / "reference_cases.csv").write_text(source_reference_cases.read_text())

    split_design_counts = {
        split: sum(1 for row in design_rows if row["split"] == split) for split in ["train", "val", "test"]
    }
    split_sample_counts = {
        split: sum(1 for row in rows if row["split"] == split) for split in ["train", "val", "test"]
    }
    metadata = copy.deepcopy(full_metadata)
    metadata["output_directory"] = _relative_to_repo(output_directory, repo_root)
    metadata["target_columns"] = list(target_columns)
    metadata["num_designs"] = len(design_rows)
    metadata["num_samples"] = len(rows)
    metadata["split_design_counts"] = split_design_counts
    metadata["split_sample_counts"] = split_sample_counts
    metadata["active_learning_train_design_ids"] = list(train_design_ids)
    metadata["data_source_note"] = (
        "Train rows were re-materialized with direct Neon reruns for active learning. "
        "Validation and test rows remain direct solver references from the base dataset."
    )
    write_json(output_directory / "dataset_metadata.json", metadata)


def _acquire_designs(
    *,
    config: ActiveLearningConfig,
    repo_root: Path,
    full_dataset: Any,
    remaining_design_ids: list[str],
    ensemble_manifest_path: Path,
    rng: np.random.Generator,
) -> tuple[list[str], dict[str, float]]:
    batch_size = min(config.acquire_designs_per_round, len(remaining_design_ids))
    if config.acquisition_policy == "random":
        chosen = rng.choice(np.asarray(remaining_design_ids, dtype=object), size=batch_size, replace=False).tolist()
        return sorted(chosen), {design_id: 0.0 for design_id in chosen}

    predictor = EnsembleScalarPredictor.from_manifest(ensemble_manifest_path)
    train_rows = [row for row in full_dataset.train.rows if row["design_id"] in remaining_design_ids]
    features = np.asarray(
        [[float(row[column]) for column in full_dataset.feature_columns] for row in train_rows],
        dtype=np.float64,
    )
    prediction = predictor.predict(features)
    sample_scores = np.mean(prediction.std_predictions, axis=1)
    score_by_design: dict[str, list[float]] = {design_id: [] for design_id in remaining_design_ids}
    for row, score in zip(train_rows, sample_scores):
        score_by_design[row["design_id"]].append(float(score))
    design_scores = {design_id: float(np.mean(values)) for design_id, values in score_by_design.items() if values}
    ordered = sorted(design_scores.items(), key=lambda item: item[1], reverse=True)
    chosen = [design_id for design_id, _ in ordered[:batch_size]]
    return chosen, design_scores


def _round_summary_row(
    *,
    config: ActiveLearningConfig,
    round_index: int,
    selected_train_designs: list[str],
    evaluation_summary: dict[str, Any],
) -> dict[str, Any]:
    report = evaluation_summary["evaluated_splits"][0]
    ood_report = evaluation_summary["ood_probe"]
    scalar_metrics = report["scalar_metrics"]["overall"]
    row: dict[str, Any] = {
        "round_index": round_index,
        "labeled_train_designs": len(selected_train_designs),
        "policy": config.acquisition_policy,
        "model_label": config.model_label,
        "test_mean_mae": scalar_metrics["mean_mae"],
        "test_mean_rmse": scalar_metrics["mean_rmse"],
        "test_mean_relative_error": scalar_metrics["mean_relative_error"],
        "test_uncertainty_error_correlation": report["uncertainty"]["overall_uncertainty_error_correlation"],
    }
    if ood_report is not None:
        row["ood_mean_mae"] = ood_report["scalar_metrics"]["overall"]["mean_mae"]
        row["ood_mean_rmse"] = ood_report["scalar_metrics"]["overall"]["mean_rmse"]
        row["ood_mean_relative_error"] = ood_report["scalar_metrics"]["overall"]["mean_relative_error"]
        row["ood_uncertainty_error_correlation"] = ood_report["uncertainty"]["overall_uncertainty_error_correlation"]
    else:
        row["ood_mean_mae"] = 0.0
        row["ood_mean_rmse"] = 0.0
        row["ood_mean_relative_error"] = 0.0
        row["ood_uncertainty_error_correlation"] = 0.0
    if config.model_family == "hybrid":
        row["field_mean_complex_mae"] = report["field_metrics"]["mean_complex_mae"]
        row["residual_predicted_mean"] = report["residual"]["global_mean"]
        row["boundary_predicted_mean"] = report["boundary"]["predicted_global_mean"]
        row["source_predicted_mean"] = report["source"]["predicted_global_mean"]
    else:
        row["field_mean_complex_mae"] = 0.0
        row["residual_predicted_mean"] = 0.0
        row["boundary_predicted_mean"] = 0.0
        row["source_predicted_mean"] = 0.0
    return row


def _write_round_plots(
    output_directory: Path,
    round_rows: list[dict[str, Any]],
    model_label: str,
    acquisition_policy: str,
) -> None:
    labeled = [int(row["labeled_train_designs"]) for row in round_rows]
    test_mae = [float(row["test_mean_mae"]) for row in round_rows]
    ood_mae = [float(row["ood_mean_mae"]) for row in round_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True)
    axes[0].plot(labeled, test_mae, marker="o")
    axes[0].set_xlabel("Labeled train designs")
    axes[0].set_ylabel("Test mean MAE")
    axes[0].set_title(f"{model_label} / {acquisition_policy}")
    axes[0].grid(alpha=0.25)
    axes[1].plot(labeled, ood_mae, marker="o")
    axes[1].set_xlabel("Labeled train designs")
    axes[1].set_ylabel("OOD mean MAE")
    axes[1].set_title(f"{model_label} / {acquisition_policy}")
    axes[1].grid(alpha=0.25)
    fig.savefig(output_directory / "error_vs_budget.png", dpi=160)
    plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
