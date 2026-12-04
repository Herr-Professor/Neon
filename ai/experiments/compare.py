"""Paired model comparisons from saved study predictions (protocol section 8).

For a (family, budget, split) and a model pair (A, B): every seed shares the same
train subset for A and B, so per sample the absolute errors (mean over targets)
are paired. Per design and seed the paired difference e_A - e_B is averaged over
the design's samples, then over seeds, giving one difference per evaluation
design. Uncertainty comes from a design-level bootstrap (designs are the
exchangeable unit; wavelengths of one design are not independent):

  delta_mae          mean over designs of (e_A - e_B); < 0 means A is better
  ci95_lo / ci95_hi  percentile bootstrap interval of delta_mae
  p_boot             two-sided bootstrap p-value (2 * min tail mass at 0)
  p_holm             Holm-adjusted within each (family, budget, split)
  rel_delta          delta_mae / mean MAE of B
  win_rate           fraction of designs where A has the lower error

Usage:
  PYTHONPATH=. .venv/bin/python -m ai.experiments.compare --study output/studies/neonbench_v1/F2_final \
      [--budget all] [--pairs gaussian_process:mlp_ensemble5 ...]
"""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

FIELDS = ["family", "budget", "split", "model_a", "model_b", "n_designs", "n_seeds",
          "mae_a", "mae_b", "delta_mae", "ci95_lo", "ci95_hi", "rel_delta", "win_rate",
          "p_boot", "p_holm"]


def load_predictions(study: Path) -> dict[tuple[str, str, str, str], dict[int, dict[str, np.ndarray]]]:
    """(family, model, budget, split) -> seed -> arrays."""
    out: dict[tuple[str, str, str, str], dict[int, dict[str, np.ndarray]]] = defaultdict(dict)
    for path in sorted((study / "predictions").glob("*.npz")):
        family, model, budget, seed, split = path.stem.split("__")
        with np.load(path, allow_pickle=False) as data:
            if "design_ids" not in data:
                raise ValueError(f"{path} has no design_ids (re-run the study with the current harness)")
            out[(family, model, budget[1:], split)][int(seed[1:])] = {
                "design_ids": data["design_ids"], "sample_ids": data["sample_ids"],
                "abs_error": np.abs(data["mean"] - data["reference"]).mean(axis=1),
            }
    return out


def paired_design_differences(runs_a: dict[int, dict], runs_b: dict[int, dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    seeds = sorted(set(runs_a) & set(runs_b))
    if not seeds:
        raise ValueError("no shared seeds")
    per_design: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for seed in seeds:
        a, b = runs_a[seed], runs_b[seed]
        if not np.array_equal(a["sample_ids"], b["sample_ids"]):
            raise ValueError(f"seed {seed}: models were evaluated on different samples")
        for design in np.unique(a["design_ids"]):
            mask = a["design_ids"] == design
            per_design[str(design)].append((float(a["abs_error"][mask].mean()), float(b["abs_error"][mask].mean())))
    designs = sorted(per_design)
    err_a = np.asarray([np.mean([p[0] for p in per_design[d]]) for d in designs])
    err_b = np.asarray([np.mean([p[1] for p in per_design[d]]) for d in designs])
    return err_a, err_b, err_a - err_b, len(seeds)


def bootstrap(diff: np.ndarray, *, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0))
    return float(lo), float(hi), float(min(1.0, max(p, 1.0 / n_boot)))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def compare(study: Path, *, budget: str | None = None, pairs: list[tuple[str, str]] | None = None,
            n_boot: int = 5000) -> list[dict[str, Any]]:
    predictions = load_predictions(study)
    groups: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    for (family, model, b, split), runs in predictions.items():
        if budget is None or b == budget:
            groups[(family, b, split)][model] = runs
    rows: list[dict[str, Any]] = []
    for (family, b, split), models in sorted(groups.items()):
        candidate_pairs = pairs or list(itertools.combinations(sorted(models), 2))
        block: list[dict[str, Any]] = []
        for model_a, model_b in candidate_pairs:
            if model_a not in models or model_b not in models:
                continue
            err_a, err_b, diff, n_seeds = paired_design_differences(models[model_a], models[model_b])
            lo, hi, p = bootstrap(diff, n_boot=n_boot)
            block.append({
                "family": family, "budget": b, "split": split, "model_a": model_a, "model_b": model_b,
                "n_designs": int(diff.size), "n_seeds": n_seeds,
                "mae_a": float(err_a.mean()), "mae_b": float(err_b.mean()),
                "delta_mae": float(diff.mean()), "ci95_lo": lo, "ci95_hi": hi,
                "rel_delta": float(diff.mean() / max(err_b.mean(), 1e-12)),
                "win_rate": float(np.mean(diff < 0.0)), "p_boot": p,
            })
        for row, adjusted in zip(block, holm([r["p_boot"] for r in block])):
            row["p_holm"] = adjusted
        rows.extend(block)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired design-bootstrap model comparisons")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", default=None)
    parser.add_argument("--pairs", nargs="*", default=None, help="model_a:model_b ...")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    pairs = [tuple(p.split(":")) for p in args.pairs] if args.pairs else None
    rows = compare(args.study, budget=args.budget, pairs=pairs)
    out = args.out or (args.study / "pairwise.csv")
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} comparisons)")


if __name__ == "__main__":
    main()
