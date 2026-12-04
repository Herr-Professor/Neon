"""Per-sample quality gates for NeonBench v0.1.

A sample is quarantined (excluded from HDF5, recorded in the failed-case
manifest) when any gate fails. Gates run after the solver exits and before the
sample can be stored.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ai.benchmark.families import QUALITY
from ai.utils import read_summary_csv

REQUIRED_SUMMARY_METRICS = (
    "max_intensity",
    "transmission_proxy",
    "reflection_proxy",
    "total_forward_flux_right",
    "total_backward_flux_left",
)


def check_sample(
    family: str,
    run_dir: Path,
    *,
    exit_code: int,
    wavelength: float,
    grid: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Return (passed, violations). run_dir is the sample's isolated output dir."""
    violations: list[str] = []

    if exit_code != 0:
        violations.append(f"non-zero exit code {exit_code}")
        return False, violations

    summary_path = run_dir / "summary.csv"
    if not summary_path.exists():
        violations.append("missing summary.csv")
        return False, violations
    summary = read_summary_csv(summary_path)
    for metric in REQUIRED_SUMMARY_METRICS:
        if metric not in summary or not math.isfinite(float(summary[metric])):
            violations.append(f"missing or non-finite metric: {metric}")
    if family != "F1":  # F1 runs with reference observables disabled by design.
        for key in ("reference_transmission_coefficient_real", "reference_transmission_coefficient_imag",
                    "reference_reflection_coefficient_real", "reference_reflection_coefficient_imag"):
            value = float(summary.get(key, math.nan))
            if not math.isfinite(value):
                violations.append(f"missing or non-finite reference observable: {key}")

    for name in ("field_real.csv", "field_imag.csv"):
        path = run_dir / name
        if not path.exists():
            violations.append(f"missing {name}")
            continue
        matrix = np.loadtxt(path, delimiter=",", ndmin=2)
        ny, nx = matrix.shape
        if ny != int(grid["grid"]["ny"]) or nx != int(grid["grid"]["nx"]):
            violations.append(f"{name} shape ({ny},{nx}) != grid ({grid['grid']['ny']},{grid['grid']['nx']})")
        if not np.all(np.isfinite(matrix)):
            violations.append(f"{name} contains NaN/Inf")

    run_log = run_dir / "run.log"
    if run_log.exists():
        text = run_log.read_text(errors="replace")
        if "Solver fallback used: true" in text:
            violations.append("solver fallback used")

    config_used = run_dir / "config_used.json"
    if config_used.exists():
        import json as _json
        used = _json.loads(config_used.read_text())
        # The solver re-emits its parsed config; compare the physics-relevant
        # fields against the canonical sample config rather than the full JSON
        # (the solver normalizes defaults, so byte equality is not expected).
        for section, keys in (
            ("grid", ("nx", "ny", "dx", "dy", "periodic_y")),
            ("physics", ("wavelength",)),
            # A binary without averaging support would silently ignore this key.
            ("geometry", ("averaging",)),
            ("source", ("x_index", "y_min_index", "y_max_index", "type")),
        ):
            for key in keys:
                if used.get(section, {}).get(key) != grid[section].get(key):
                    violations.append(
                        f"config_used.json {section}.{key} "
                        f"({used.get(section, {}).get(key)}) != canonical ({grid[section].get(key)})"
                    )

    thresholds = QUALITY[family]
    if family in ("F2", "F3", "F5") and thresholds["closure_max"] is not None:
        closure = abs(float(summary.get("energy_closure_error", math.nan)))
        if not math.isfinite(closure) or closure > thresholds["closure_max"]:
            violations.append(f"closure {closure} exceeds {thresholds['closure_max']}")
    if family == "F4" and thresholds["closure_max"] is not None:
        closure = abs(float(summary.get("energy_closure_error", math.nan)))
        if not math.isfinite(closure) or closure > thresholds["closure_max"]:
            violations.append(f"closure {closure} exceeds {thresholds['closure_max']}")
    if family == "F6":
        absorption = float(summary.get("absorption", math.nan))
        if not math.isfinite(absorption) or absorption < thresholds["absorption_min"]:
            violations.append(f"absorption {absorption} below {thresholds['absorption_min']}")
        # For a lossy family 1 - T - R *is* the absorption, so it is not an error
        # term: gating it at closure_max rejected every strong absorber (2026-11-15
        # fix). Integrity here = no spurious gain and physical T, R; the energy
        # balance A_vol ~ 1 - T - R is gated in the generator once A_vol is known
        # (see F6_ENERGY_BALANCE_TOL).
        closure = float(summary.get("energy_closure_error", math.nan))
        gain_tol = thresholds["closure_max"]
        if not math.isfinite(closure) or closure < -gain_tol or closure > 1.0:
            violations.append(f"1-T-R = {closure} outside [-{gain_tol}, 1] (spurious gain or unphysical)")

    return not violations, violations


# F6: |A_vol / (1 - T - R) - 1| must stay within this (same gate as ctest #25).
F6_ENERGY_BALANCE_TOL = 0.02


def energy_balance_violation(family: str, targets: dict[str, Any]) -> str | None:
    if family != "F6":
        return None
    absorption = targets.get("absorption_1tr")
    a_vol = targets.get("A_vol")
    if absorption is None or a_vol is None:
        return "missing A_vol/absorption_1tr targets"
    if absorption > 1e-9 and abs(a_vol / absorption - 1.0) > F6_ENERGY_BALANCE_TOL:
        return f"energy balance A_vol/(1-T-R) = {a_vol / absorption:.4f} outside 1 +/- {F6_ENERGY_BALANCE_TOL}"
    return None
