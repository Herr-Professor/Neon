"""Point and uncertainty metrics shared by the multi-seed study (protocol section 6)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

# Two-sided Gaussian z for the nominal interval levels we report.
_Z = {0.5: 0.6744897501960817, 0.9: 1.6448536269514722, 0.95: 1.959963984540054}


def point_metrics(reference: np.ndarray, prediction: np.ndarray, target_columns: list[str]) -> dict[str, Any]:
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction shapes differ")
    per_target: dict[str, dict[str, float]] = {}
    for index, name in enumerate(target_columns):
        error = prediction[:, index] - reference[:, index]
        per_target[name] = {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "max_abs": float(np.max(np.abs(error))),
        }
    return {
        "mean_mae": float(np.mean([m["mae"] for m in per_target.values()])),
        "mean_rmse": float(np.mean([m["rmse"] for m in per_target.values()])),
        "worst_abs": float(max(m["max_abs"] for m in per_target.values())),
        "per_target": per_target,
    }


def uncertainty_metrics(
    reference: np.ndarray,
    prediction: np.ndarray,
    std: np.ndarray,
    target_columns: list[str],
) -> dict[str, Any]:
    """Gaussian-predictive calibration: interval coverage, NLL, and how well the
    predicted std ranks the actual error (Spearman). std is floored at 1e-9."""
    std = np.maximum(std, 1.0e-9)
    error = prediction - reference
    abs_error = np.abs(error)
    per_target: dict[str, dict[str, float]] = {}
    for index, name in enumerate(target_columns):
        e, s = error[:, index], std[:, index]
        entry: dict[str, float] = {
            f"coverage_{int(level * 100)}": float(np.mean(np.abs(e) <= z * s))
            for level, z in _Z.items()
        }
        entry["mean_std"] = float(np.mean(s))
        entry["nll"] = float(np.mean(0.5 * np.log(2.0 * np.pi * s**2) + 0.5 * (e / s) ** 2))
        if len(e) >= 3 and np.ptp(s) > 0 and np.ptp(np.abs(e)) > 0:
            entry["spearman_err_std"] = float(stats.spearmanr(np.abs(e), s).statistic)
        else:
            entry["spearman_err_std"] = float("nan")
        per_target[name] = entry
    flat_err, flat_std = abs_error.ravel(), std.ravel()
    return {
        "coverage_90": float(np.mean(flat_err <= _Z[0.9] * flat_std)),
        "coverage_95": float(np.mean(flat_err <= _Z[0.95] * flat_std)),
        "mean_nll": float(np.mean([m["nll"] for m in per_target.values()])),
        "per_target": per_target,
    }
