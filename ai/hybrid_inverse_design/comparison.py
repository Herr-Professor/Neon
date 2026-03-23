from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.hybrid_inverse_design.screening import load_hybrid_inverse_design_config, run_hybrid_inverse_design
from ai.inverse_design.screening import load_inverse_design_config, run_inverse_design
from ai.utils import ensure_directory, load_json, resolve_repo_path, write_csv_rows, write_json


@dataclass(frozen=True)
class InverseDesignComparisonConfig:
    baseline_config_path: Path
    hybrid_config_path: Path
    enhanced_config_path: Path
    output_directory: Path
    overwrite_output: bool


def load_inverse_design_comparison_config(config_path: Path, repo_root: Path) -> InverseDesignComparisonConfig:
    payload = load_json(config_path)
    return InverseDesignComparisonConfig(
        baseline_config_path=resolve_repo_path(repo_root, payload["baseline_config_path"]),
        hybrid_config_path=resolve_repo_path(repo_root, payload["hybrid_config_path"]),
        enhanced_config_path=resolve_repo_path(repo_root, payload["enhanced_config_path"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        overwrite_output=bool(payload.get("overwrite_output", False)),
    )


def run_inverse_design_comparison(
    config: InverseDesignComparisonConfig,
    *,
    repo_root: Path,
    build_dir: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)

    baseline_config = load_inverse_design_config(config.baseline_config_path, repo_root)
    baseline_summary = run_inverse_design(
        baseline_config,
        repo_root=repo_root,
        build_dir=build_dir,
    )

    hybrid_config = load_hybrid_inverse_design_config(config.hybrid_config_path, repo_root)
    hybrid_summary = run_hybrid_inverse_design(
        hybrid_config,
        repo_root=repo_root,
        build_dir=build_dir,
    )

    enhanced_config = load_hybrid_inverse_design_config(config.enhanced_config_path, repo_root)
    enhanced_summary = run_hybrid_inverse_design(
        enhanced_config,
        repo_root=repo_root,
        build_dir=build_dir,
    )

    comparison_rows = [
        _build_baseline_row(baseline_summary),
        _build_hybrid_row("model_b_current", hybrid_summary),
        _build_hybrid_row("model_c_enhanced", enhanced_summary),
    ]
    write_csv_rows(
        config.output_directory / "best_candidate_comparison.csv",
        list(comparison_rows[0].keys()),
        comparison_rows,
    )
    _write_direct_objective_plot(config.output_directory / "best_candidate_direct_objective.png", comparison_rows)

    summary = {
        "baseline_config_path": _relative_to_repo(config.baseline_config_path, repo_root),
        "hybrid_config_path": _relative_to_repo(config.hybrid_config_path, repo_root),
        "enhanced_config_path": _relative_to_repo(config.enhanced_config_path, repo_root),
        "output_directory": _relative_to_repo(config.output_directory, repo_root),
        "best_candidates": comparison_rows,
        "notes": [
            "All rows report the best directly re-evaluated candidate from each screening workflow.",
            "These remain dense-grid screening studies rather than mature inverse optimizers.",
            "Direct Neon reevaluation is still the decisive ranking step for all three models.",
        ],
    }
    write_json(config.output_directory / "comparison_summary.json", summary)
    return summary


def _build_baseline_row(summary: dict[str, Any]) -> dict[str, Any]:
    best_surrogate = summary["best_surrogate_candidate"]
    best_direct = summary["best_direct_candidate"]
    row: dict[str, Any] = {
        "model_label": "model_a_baseline",
        "screening_checkpoint": summary["checkpoint_path"],
        "wavelength": summary["wavelength"],
        "surrogate_objective": float(best_surrogate["objective"]),
        "direct_objective": float(best_direct["direct_objective"]),
        "thickness": float(best_direct["thickness"]),
        "epsilon_real": float(best_direct["epsilon_real"]),
        "in_training_domain": bool(best_direct["in_training_domain"]),
    }
    for key, value in best_direct.items():
        if key.startswith("direct_") and key not in {"direct_objective", "direct_summary_path"}:
            row[key] = float(value)
    row["direct_summary_path"] = best_direct["direct_summary_path"]
    return row


def _build_hybrid_row(model_label: str, summary: dict[str, Any]) -> dict[str, Any]:
    best_hybrid = summary["best_hybrid_candidate"]
    best_direct = summary["best_direct_candidate"]
    row: dict[str, Any] = {
        "model_label": model_label,
        "screening_checkpoint": summary["checkpoint_path"],
        "wavelength": summary["wavelength"],
        "surrogate_objective": float(best_hybrid["objective"]),
        "direct_objective": float(best_direct["direct_objective"]),
        "thickness": float(best_direct["thickness"]),
        "epsilon_real": float(best_direct["epsilon_real"]),
        "in_training_domain": bool(best_direct["in_training_domain"]),
    }
    for key, value in best_direct.items():
        if key.startswith("direct_") and key not in {"direct_objective", "direct_summary_path"}:
            row[key] = float(value)
    row["direct_summary_path"] = best_direct["direct_summary_path"]
    return row


def _write_direct_objective_plot(output_path: Path, rows: list[dict[str, Any]]) -> None:
    labels = [str(row["model_label"]) for row in rows]
    values = [float(row["direct_objective"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.bar(np.arange(len(rows)), values, color=["tab:gray", "tab:blue", "tab:green"])
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Direct objective")
    ax.set_title("Best Directly Re-evaluated Candidate")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
