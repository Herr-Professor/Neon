from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai.hybrid.workflow import load_hybrid_training_config, train_hybrid_from_config
from ai.training.workflow import load_training_config, train_from_config
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class EnsembleTrainingConfig:
    model_family: str
    model_label: str
    base_config_path: Path
    output_directory: Path
    member_seeds: list[int]
    overwrite_output: bool
    target_columns: list[str] | None


def load_ensemble_training_config(config_path: Path, repo_root: Path) -> EnsembleTrainingConfig:
    payload = load_json(config_path)
    member_seeds = payload.get("member_seeds")
    if member_seeds is None:
        ensemble_size = int(payload.get("ensemble_size", 5))
        seed_start = int(payload.get("seed_start", 7))
        seed_stride = int(payload.get("seed_stride", 2))
        member_seeds = [seed_start + seed_stride * index for index in range(ensemble_size)]
    return EnsembleTrainingConfig(
        model_family=str(payload["model_family"]),
        model_label=str(payload.get("model_label", payload["model_family"])),
        base_config_path=resolve_repo_path(repo_root, payload["base_config_path"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        member_seeds=[int(value) for value in member_seeds],
        overwrite_output=bool(payload.get("overwrite_output", False)),
        target_columns=(list(payload["target_columns"]) if payload.get("target_columns") else None),
    )


def train_ensemble_from_config(config: EnsembleTrainingConfig, repo_root: Path) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    base_payload = load_json(config.base_config_path)

    member_rows: list[dict[str, Any]] = []
    member_checkpoints: list[str] = []
    for member_index, seed in enumerate(config.member_seeds):
        member_directory = config.output_directory / f"member_{member_index:02d}"
        ensure_directory(member_directory, overwrite=True)
        member_payload = _member_payload(
            base_payload=base_payload,
            model_family=config.model_family,
            member_directory=member_directory,
            seed=seed,
            target_columns=config.target_columns,
        )
        config_path = member_directory / "train_config.json"
        write_json(config_path, member_payload)
        if config.model_family == "baseline":
            member_config = load_training_config(config_path, repo_root)
            summary = train_from_config(member_config, repo_root)
        elif config.model_family == "hybrid":
            member_config = load_hybrid_training_config(config_path, repo_root)
            summary = train_hybrid_from_config(member_config, repo_root)
        else:
            raise ValueError(f"Unsupported ensemble model family: {config.model_family}")

        checkpoint_path = repo_root / summary["checkpoint_path"]
        member_checkpoints.append(checkpoint_path.resolve().as_posix())
        member_rows.append(
            {
                "member_index": member_index,
                "seed": seed,
                "checkpoint_path": checkpoint_path.resolve().as_posix(),
                "best_epoch": int(summary["best_epoch"]),
                "best_val_loss": float(summary.get("best_val_loss", summary.get("best_val_total", 0.0))),
            }
        )

    write_csv_rows(config.output_directory / "member_training_summary.csv", list(member_rows[0].keys()), member_rows)
    manifest = {
        "model_family": config.model_family,
        "model_label": config.model_label,
        "base_config_path": config.base_config_path.resolve().as_posix(),
        "output_directory": config.output_directory.resolve().as_posix(),
        "member_seeds": config.member_seeds,
        "target_columns": config.target_columns,
        "member_checkpoints": member_checkpoints,
        "member_directories": [(config.output_directory / f"member_{index:02d}").resolve().as_posix() for index in range(len(config.member_seeds))],
    }
    write_json(config.output_directory / "ensemble_manifest.json", manifest)
    return manifest


def _member_payload(
    *,
    base_payload: dict[str, Any],
    model_family: str,
    member_directory: Path,
    seed: int,
    target_columns: list[str] | None,
) -> dict[str, Any]:
    payload = copy.deepcopy(base_payload)
    payload["seed"] = seed
    payload["overwrite_output"] = True
    payload["experiment_directory"] = member_directory.resolve().as_posix()
    if target_columns is not None and model_family == "baseline":
        payload["target_columns"] = list(target_columns)
    return payload
