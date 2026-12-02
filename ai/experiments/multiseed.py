"""Multi-seed scalar-observable study on NeonBench (protocol sections 5, 6, 7, 8).

For each dataset (family), training budget and seed, every model is fit on a
design-level subset of the ID train split (validation for selection only) and
evaluated on test and on every OOD split.

Training budgets (``train_design_budgets``): integers are design counts,
floats in (0, 1] are fractions of the train designs, ``"all"`` is every train
design. For each (budget, seed) the train designs are drawn without replacement
with that seed, so seed statistics include data-sampling variance; at ``"all"``
only model randomness varies (deterministic models then have zero spread).

Deep ensembles are built from independently seeded MLPs on the same subset:
for study seed s, members use seeds 1000 * (s + 1) + m.

Post-hoc calibration: for every model with a predictive std, a per-target
variance scale c_k = sqrt(mean((e / std)^2)) (the NLL-optimal rescaling of a
Gaussian predictive) is fit on a calibration split and the ``*_cal`` columns
report coverage / NLL with std * c_k. By default (``calibration_split:
"val_half"``) the validation designs are halved: one half selects / early-stops,
the other only calibrates, so calibration is disjoint from model fitting and
selection. ``"val"`` reuses the whole validation split for both (optimistic).

MLP tuning: ``model_config.mlp.candidates`` is the declared search space; the
chosen override (recorded in the ``selected`` column) is reused by the ensemble
members for the same (budget, seed).

Outputs (in ``output_directory``):
  runs.csv          one row per (family, model, budget, seed, split)
  aggregated.csv    mean / std / 95% t-interval across seeds per (family, model, budget, split)
  summary.json      config, dataset provenance, environment, timings
  predictions/      per-run predictions (npz) for later paired analyses

Usage:
  PYTHONPATH=. .venv/bin/python -m ai.experiments.multiseed --config <study.json>
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats

from ai.datasets.neonbench import load_neonbench_dataset, ood_split_names
from ai.datasets.tabular import SplitArray, TabularDataset, apply_design_limits_with_seed
from ai.experiments.metrics import point_metrics, uncertainty_metrics
from ai.experiments import hybrid
from ai.experiments.models import fit_model, mlp_member_config
from ai.utils import load_json, resolve_repo_path, write_csv_rows, write_json

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_FIELDS = [
    "family", "model", "budget", "train_designs", "total_designs", "train_samples", "seed", "split",
    "n_samples", "n_designs",
    "mean_mae", "mean_rmse", "worst_abs",
    "coverage_90", "coverage_95", "mean_nll", "spearman_err_std",
    "coverage_90_cal", "coverage_95_cal", "mean_nll_cal",
    "fit_seconds", "selected",
]
AGG_METRICS = [
    "mean_mae", "mean_rmse", "worst_abs", "coverage_90", "mean_nll", "spearman_err_std",
    "coverage_90_cal", "mean_nll_cal", "train_designs", "total_designs",
]

HYBRID_MODELS = {"hybrid_b": "B", "hybrid_c": "C"}

Predictor = Callable[[np.ndarray], tuple[np.ndarray, "np.ndarray | None"]]


def run_study(config: dict[str, Any], *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    output_dir = resolve_repo_path(repo_root, config["output_directory"])
    if output_dir.exists() and any(output_dir.iterdir()) and not config.get("overwrite_output", False):
        raise FileExistsError(
            f"{output_dir} is not empty; set overwrite_output=true or choose a new directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)

    seeds = [int(s) for s in config.get("seeds", [0, 1, 2, 3, 4])]
    models = list(config.get("models", ["ridge", "random_forest", "gaussian_process", "mlp"]))
    model_configs = config.get("model_config", {})
    n_members = int(config.get("ensemble", {"members": 5}).get("members", 0))
    budgets = list(config.get("train_design_budgets", ["all"]))
    save_predictions = bool(config.get("save_predictions", True))
    count_validation = bool(config.get("budget_counts_validation", False))
    calibration_mode = str(config.get("calibration_split", "val_half"))
    min_train = int(config.get("min_train_samples", 4))

    rows: list[dict[str, Any]] = []
    datasets_meta: dict[str, Any] = {}
    skipped_datasets: dict[str, str] = {}
    skipped_budgets: list[dict[str, Any]] = []
    hybrid_info: list[dict[str, Any]] = []
    started = time.time()
    for entry in config["datasets"]:
        dataset = load_neonbench_dataset(
            resolve_repo_path(repo_root, entry["path"]),
            feature_columns=entry.get("feature_columns"),
            target_columns=entry.get("target_columns"),
            include_ood=bool(entry.get("include_ood", True)),
        )
        family = dataset.metadata["family"]
        eval_splits = [s for s in ["test", *ood_split_names(dataset)] if dataset.splits[s].features.shape[0] > 0]
        datasets_meta[family] = dataset.metadata
        if dataset.train.features.shape[0] < min_train or not eval_splits:
            reason = (
                f"train split has {dataset.train.features.shape[0]} samples (< {min_train})"
                if eval_splits else "no non-empty test/OOD split"
            )
            skipped_datasets[family] = reason
            print(f"skipping {family}: {reason}")
            continue
        n_train_designs = len({r["design_id"] for r in dataset.train.rows})

        for budget in budgets:
            # With budget_counts_validation the budget is every labelled design a
            # model may touch: train + selection + calibration, in the dataset's
            # own train:val proportion.
            n_val_designs = len({r["design_id"] for r in dataset.val.rows})
            pool = n_train_designs + (n_val_designs if count_validation else 0)
            n_total = resolve_budget(budget, pool)
            if n_total is None:
                skipped_budgets.append({"family": family, "budget": budget, "reason": f"exceeds {pool} train designs"})
                continue
            n_designs, n_val = n_total, None
            if count_validation:
                n_val = min(n_val_designs, max(2, round(n_total * n_val_designs / pool)))
                n_designs = n_total - n_val
            for seed in seeds:
                subset = _train_subset(dataset, n_designs, n_train_designs, seed)
                if n_val is not None and n_val < n_val_designs:
                    subset = apply_design_limits_with_seed(subset, {"val": n_val}, selection_seed=seed)
                if subset.train.features.shape[0] < min_train:
                    skipped_budgets.append({"family": family, "budget": budget, "seed": seed, "reason": "too few samples"})
                    continue
                select_split, calibration_split = split_validation(subset.val, calibration_mode, seed)
                context = {
                    "family": family, "budget": str(budget), "train_designs": n_designs,
                    "total_designs": n_total,
                    "train_samples": int(subset.train.features.shape[0]), "seed": seed,
                }
                selected_mlp: dict[str, Any] | None = None
                for model_name in models:
                    t0 = time.time()
                    if model_name in HYBRID_MODELS:
                        if not hybrid.supports(family):
                            continue  # centerline-window hybrids exist for F2/F3 only
                        hybrid_config = {
                            **model_configs.get(model_name, {}),
                            "family": family, "variant": HYBRID_MODELS[model_name],
                            "dataset_path": str(resolve_repo_path(repo_root, entry["path"]).resolve()),
                            "feature_columns": dataset.feature_columns,
                        }
                        predict, info = hybrid.fit_hybrid(subset.train, select_split, seed=seed, config=hybrid_config)
                        hybrid_info.append({**context, "model": model_name, **{
                            k: info[k] for k in ("selected", "best_epoch", "val_field_rel_l2", "val_physics_residual")
                        }})
                        _evaluate(rows, output_dir, context, model_name, predict, subset, eval_splits,
                                  time.time() - t0, save_predictions, calibration_split, selected=info.get("selected"))
                        continue
                    fitted = fit_model(
                        model_name, subset.train, select_split, seed=seed,
                        config=model_configs.get(model_name, {}),
                    )
                    if model_name == "mlp":
                        selected_mlp = fitted.info.get("selected")
                    _evaluate(rows, output_dir, context, model_name, fitted.predict, subset, eval_splits,
                              time.time() - t0, save_predictions, calibration_split,
                              selected=fitted.info.get("selected"))
                if n_members > 1:
                    t0 = time.time()
                    member_config = mlp_member_config(model_configs.get("mlp", {}), selected_mlp)
                    members = [
                        fit_model("mlp", subset.train, select_split, seed=1000 * (seed + 1) + member,
                                  config=member_config)
                        for member in range(n_members)
                    ]

                    def ensemble(features: np.ndarray, members=members):
                        preds = np.stack([m.predict(features)[0] for m in members])
                        return preds.mean(axis=0), preds.std(axis=0, ddof=1)

                    _evaluate(rows, output_dir, context, f"mlp_ensemble{n_members}", ensemble, subset,
                              eval_splits, time.time() - t0, save_predictions, calibration_split,
                              selected=selected_mlp)
            print(f"{family} budget={budget} ({n_designs} designs) done, {time.time() - started:.0f}s")

    aggregated = aggregate(rows)
    write_csv_rows(output_dir / "runs.csv", RUN_FIELDS, rows)
    agg_fields = ["family", "model", "budget", "split", "n_seeds"] + [
        f"{m}_{s}" for m in AGG_METRICS for s in ("mean", "std", "ci95_lo", "ci95_hi")
    ]
    write_csv_rows(output_dir / "aggregated.csv", agg_fields, aggregated)
    summary = {
        "config": config,
        "seeds": seeds,
        "models": models + ([f"mlp_ensemble{n_members}"] if n_members > 1 else []),
        "budgets": [str(b) for b in budgets],
        "datasets": datasets_meta,
        "skipped_datasets": skipped_datasets,
        "skipped_budgets": skipped_budgets,
        "environment": _environment(),
        "elapsed_seconds": time.time() - started,
        "n_runs": len(rows),
        "hybrid_fits": hybrid_info,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def resolve_budget(budget: Any, n_train_designs: int) -> int | None:
    """Design count for a budget, or None if it exceeds the available designs."""
    if budget == "all":
        return n_train_designs
    if isinstance(budget, float) and 0.0 < budget <= 1.0:
        return max(1, int(round(budget * n_train_designs)))
    count = int(budget)
    return count if 0 < count <= n_train_designs else None


def _train_subset(dataset: TabularDataset, n_designs: int, n_train_designs: int, seed: int) -> TabularDataset:
    if n_designs >= n_train_designs:
        return dataset
    return apply_design_limits_with_seed(dataset, {"train": n_designs}, selection_seed=seed)


def split_validation(val: SplitArray, mode: str, seed: int) -> tuple[SplitArray, SplitArray]:
    """(selection split, calibration split).

    ``val_half``: the validation designs are split in two by design identity with
    ``seed``; one half is used for early stopping / hyperparameter selection, the
    other only to fit the post-hoc variance scale, so calibration never sees data
    that influenced the model. ``val``: both roles use the full validation split
    (the v1-dev behaviour, mildly optimistic).
    """
    if mode == "val":
        return val, val
    if mode != "val_half":
        raise ValueError(f"unknown calibration_split '{mode}'")
    designs = sorted({r["design_id"] for r in val.rows})
    if len(designs) < 2:
        return val, val
    rng = np.random.default_rng(10_000 + seed)
    calibration = set(rng.permutation(np.asarray(designs, dtype=object))[: len(designs) // 2].tolist())

    def take(keep) -> SplitArray:
        index = [i for i, r in enumerate(val.rows) if keep(r["design_id"])]
        return SplitArray(features=val.features[index], targets=val.targets[index], rows=[val.rows[i] for i in index])

    return take(lambda d: d not in calibration), take(lambda d: d in calibration)


def _evaluate(rows, output_dir, context, model_name, predict: Predictor, dataset: TabularDataset,
              eval_splits, fit_seconds, save_predictions, calibration_split: SplitArray,
              selected: dict[str, Any] | None = None) -> None:
    scale = _calibration_scale(predict, calibration_split, dataset.target_columns)
    for split in eval_splits:
        data = dataset.splits[split]
        mean, std = predict(data.features)
        row = _row(context, model_name, split, data, dataset.target_columns, mean, std, scale, fit_seconds)
        row["selected"] = "" if not selected else json.dumps(selected, sort_keys=True, separators=(",", ":"))
        rows.append(row)
        if save_predictions:
            path = output_dir / "predictions" / (
                f"{context['family']}__{model_name}__b{context['budget']}__s{context['seed']}__{split}.npz"
            )
            np.savez_compressed(
                path,
                sample_ids=np.asarray([r["sample_id"] for r in data.rows]),
                design_ids=np.asarray([r["design_id"] for r in data.rows]),
                reference=data.targets,
                mean=mean,
                std=np.full_like(mean, np.nan) if std is None else std,
                calibration_scale=np.full(mean.shape[1], np.nan) if scale is None else scale,
                target_columns=np.asarray(dataset.target_columns),
            )


def _calibration_scale(predict: Predictor, val: SplitArray, target_columns: list[str]) -> np.ndarray | None:
    if val.features.shape[0] < 2:
        return None
    mean, std = predict(val.features)
    if std is None:
        return None
    z = (mean - val.targets) / np.maximum(std, 1.0e-9)
    return np.sqrt(np.mean(z**2, axis=0))


def _row(context, model, split, data: SplitArray, target_columns, mean, std, scale, fit_seconds) -> dict[str, Any]:
    point = point_metrics(data.targets, mean, target_columns)
    nan = float("nan")
    row: dict[str, Any] = {
        **context, "model": model, "split": split,
        "n_samples": int(data.features.shape[0]),
        "n_designs": len({r["design_id"] for r in data.rows}),
        "mean_mae": point["mean_mae"], "mean_rmse": point["mean_rmse"], "worst_abs": point["worst_abs"],
        "coverage_90": nan, "coverage_95": nan, "mean_nll": nan, "spearman_err_std": nan,
        "coverage_90_cal": nan, "coverage_95_cal": nan, "mean_nll_cal": nan,
        "fit_seconds": round(fit_seconds, 3),
    }
    if std is not None:
        unc = uncertainty_metrics(data.targets, mean, std, target_columns)
        spearman = [m["spearman_err_std"] for m in unc["per_target"].values()]
        row.update({
            "coverage_90": unc["coverage_90"], "coverage_95": unc["coverage_95"], "mean_nll": unc["mean_nll"],
            "spearman_err_std": float(np.nanmean(spearman)) if np.any(np.isfinite(spearman)) else nan,
        })
        if scale is not None:
            cal = uncertainty_metrics(data.targets, mean, std * scale, target_columns)
            row.update({
                "coverage_90_cal": cal["coverage_90"], "coverage_95_cal": cal["coverage_95"],
                "mean_nll_cal": cal["mean_nll"],
            })
    return row


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["family"], row["model"], row["budget"], row["split"]), []).append(row)
    out: list[dict[str, Any]] = []
    for (family, model, budget, split), group in sorted(grouped.items()):
        record: dict[str, Any] = {
            "family": family, "model": model, "budget": budget, "split": split, "n_seeds": len(group),
        }
        for metric in AGG_METRICS:
            values = np.asarray([float(r[metric]) for r in group], dtype=float)
            values = values[np.isfinite(values)]
            mean = float(values.mean()) if values.size else float("nan")
            std = float(values.std(ddof=1)) if values.size > 1 else float("nan")
            half = float(stats.t.ppf(0.975, values.size - 1) * std / np.sqrt(values.size)) if values.size > 1 else float("nan")
            record.update({
                f"{metric}_mean": mean, f"{metric}_std": std,
                f"{metric}_ci95_lo": mean - half, f"{metric}_ci95_hi": mean + half,
            })
        out.append(record)
    return out


def _environment() -> dict[str, str]:
    import sklearn
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NeonBench multi-seed scalar study")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    summary = run_study(load_json(args.config))
    print(json.dumps({k: summary[k] for k in ("models", "budgets", "seeds", "n_runs", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
