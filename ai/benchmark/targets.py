"""Headline and diagnostic targets per NeonBench v0.1 family.

- F1: effective wavenumber from a linear phase fit over the monitor interval
  (>= 10 lambda of propagation) vs k0 sqrt(eps); y-uniformity of the interior.
- F2/F3/F5: complex t/r from the reference-normalized summary, T/R, closure.
- F4: transmission spectrum over the resonance probes; peak location vs the
  Fabry-Perot estimate 2 L sqrt(eps) / m.
- F5: exterior complex field (stored; label) + t/r diagnostics.
- F6: normalized volumetric absorption
      A_vol = k0^2 sum_Omega_loss eps'' |E|^2 dx dy / (k_x,bg L_y |A+_ref|^2)
  with the forward reference amplitude computed from the written reference
  field; plus exterior field and t/r diagnostics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ai.benchmark.families import resonance_wavelength
from ai.utils import load_json, read_summary_csv

CENTERLINE_COLUMNS = [
    "position", "real", "imag", "intensity", "phase",
    "forward_flux", "backward_flux", "forward_amplitude_real",
    "forward_amplitude_imag", "backward_amplitude_real", "backward_amplitude_imag",
]


def _read_matrix_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def _read_centerline(run_dir: Path) -> dict[str, np.ndarray]:
    rows = np.genfromtxt(run_dir / "centerline.csv", delimiter=",", names=True, dtype=float)
    names = rows.dtype.names
    return {name: np.asarray(rows[name]) for name in names}


def _unwrapped_phase(samples: np.ndarray) -> np.ndarray:
    return np.unwrap(samples)


def f1_targets(run_dir: Path, wavelength: float, epsilon_real: float) -> dict[str, Any]:
    """Phase fit over the monitor interval; k_eff vs k0 sqrt(eps) ratio."""
    centerline = _read_centerline(run_dir)
    positions = centerline["position"]
    phase = _unwrapped_phase(centerline["phase"])
    k0 = 2.0 * math.pi / wavelength
    k_background = k0 * math.sqrt(epsilon_real)
    # Fit only inside the monitor interval: the line source emits in both
    # directions, so left of the source the phase runs backwards, and the
    # x-PML distorts the phase at both ends; a full-domain fit is biased by
    # those regions (measured ~1.4% at lambda = 0.7).
    config = load_json(run_dir / "config.json")
    dx = float(config["grid"]["dx"])
    left = int(config["monitors"]["left_x_index"]) * dx
    right = int(config["monitors"]["right_x_index"]) * dx
    mask = (positions >= left) & (positions <= right)
    if mask.sum() < 2:
        mask = np.ones_like(positions, dtype=bool)
    slope, intercept = np.polyfit(positions[mask], phase[mask], 1)
    k_eff = float(slope)
    # Propagation span must cover >= 10 wavelengths (phase change >= 20 pi).
    span = float(positions[mask][-1] - positions[mask][0])
    phase_span = float(phase[mask][-1] - phase[mask][0])
    return {
        "k_eff": k_eff,
        "k_background": k_background,
        "phase_ratio": k_eff / k_background,
        "phase_span": phase_span,
        "propagation_wavelengths": span / wavelength,
        "phase_error": abs(k_eff - k_background) / abs(k_background),
    }


def f1_y_uniformity(run_dir: Path, grid: dict[str, Any]) -> dict[str, Any]:
    """|E| spread across the unique ring rows at interior x columns (away from
    source column and x-PML)."""
    field_real = _read_matrix_csv(run_dir / "field_real.csv")
    field_imag = _read_matrix_csv(run_dir / "field_imag.csv")
    magnitude = np.hypot(field_real, field_imag)
    ny, nx = magnitude.shape
    unique_rows = ny - 1  # periodic: row ny-1 duplicates row 0
    pml_cells = 0
    absorber = grid.get("physics", {}).get("absorbing_layer", {})
    if absorber.get("enabled") and absorber.get("mode") == "pml":
        pml_cells = int(absorber.get("pml", {}).get("cells", 0))
    source_index = int(grid["source"]["x_index"])
    spread: list[float] = []
    for i in range(max(2, pml_cells + 1), nx - 1 - pml_cells):
        if i == source_index:
            continue
        column = magnitude[:unique_rows, i]
        mean = float(column.mean())
        if mean > 0.0:
            spread.append(float((column.max() - column.min()) / mean))
    return {"y_uniformity_worst": max(spread) if spread else float("nan"),
            "y_uniformity_columns": len(spread)}


def _complex_pair(summary: dict[str, float], prefix: str) -> complex:
    return complex(summary[f"{prefix}_real"], summary[f"{prefix}_imag"])


def reference_observables(summary: dict[str, float]) -> dict[str, Any]:
    t = _complex_pair(summary, "reference_transmission_coefficient")
    r = _complex_pair(summary, "reference_reflection_coefficient")
    return {
        "t_real": t.real, "t_imag": t.imag, "T": float(summary.get("transmission", float("nan"))),
        "r_real": r.real, "r_imag": r.imag, "R": float(summary.get("reflection", float("nan"))),
        "closure": float(summary.get("energy_closure_error", float("nan"))),
        "absorption_1tr": float(summary.get("absorption", float("nan"))),
    }


def _discrete_cavity_resonance(run_dir: Path, params: dict[str, float]) -> float:
    """Resonance wavelength of the cavity the solver actually discretized.

    The face quantization leaves the covered cavity at (covered_cells * dx),
    not the nominal thickness (e.g. thickness 1.0 at dx = 0.025 covers 41
    cells = 1.025), and the 5-point stencil resonates at the discrete
    wavenumber k = (2/dx) asin(k0 sqrt(eps) dx / 2), so the m-th Fabry-Perot
    mode sits at lambda = pi sqrt(eps) dx / sin(m pi dx / (2 L_covered)),
    which reduces to 2 L sqrt(eps) / m as dx -> 0."""
    epsilon_map = _read_matrix_csv(run_dir / "epsilon_real.csv")
    row = epsilon_map.shape[0] // 2
    covered = [i for i, value in enumerate(epsilon_map[row]) if value > 1.01]
    lam_nominal = resonance_wavelength(params)
    if not covered:
        return lam_nominal
    n_cells = covered[-1] - covered[0] + 1
    epsilon = float(epsilon_map[row, covered[0]])
    m = max(1.0, float(params.get("m", 1.0)))
    config = load_json(run_dir / "config.json")
    dx = float(config["grid"]["dx"])
    if config.get("geometry", {}).get("averaging") == "arithmetic":
        # Area averaging keeps the nominal length and permittivity.
        n_cells = float(params["thickness"]) / dx
        epsilon = float(params["epsilon_real"])
    return math.pi * math.sqrt(epsilon) * dx / math.sin(m * math.pi / (2.0 * n_cells))


def f4_spectrum_targets(
    probe_runs: list[tuple[float, Path]],
    params: dict[str, float],
) -> dict[str, Any]:
    """Transmission vs probe wavelength; peak location vs the discrete
    Fabry-Perot resonance of the covered cavity cells."""
    points: list[tuple[float, float]] = []
    for wavelength, run_dir in probe_runs:
        summary = read_summary_csv(run_dir / "summary.csv")
        points.append((wavelength, float(summary["transmission"])))
    points.sort(key=lambda item: item[0])
    lambdas = np.asarray([p[0] for p in points])
    values = np.asarray([p[1] for p in points])
    peak_index = int(np.argmax(values))
    lam_peak = float(lambdas[peak_index])
    lam_res = _discrete_cavity_resonance(probe_runs[0][1], params)
    # Parabolic refinement around the discrete peak; the vertex is only
    # accepted inside the window (a peak at the window edge extrapolates
    # to a nonsense root otherwise).
    if 0 < peak_index < len(points) - 1:
        x, y = lambdas[peak_index - 1:peak_index + 2], values[peak_index - 1:peak_index + 2]
        denominator = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
        if abs(denominator) > 0.0:
            a = ((x[2] - x[1]) * y[0] + (x[0] - x[2]) * y[1] + (x[1] - x[0]) * y[2]) / denominator
            b = ((x[2] * x[2] - x[1] * x[1]) * y[0] + (x[0] * x[0] - x[2] * x[2]) * y[1]
                 + (x[1] * x[1] - x[0] * x[0]) * y[2]) / denominator
            if abs(a) > 1.0e-15:
                vertex = float(-b / (2.0 * a))
                if x[0] <= vertex <= x[2]:
                    lam_peak = vertex
    return {
        "lambda_peak": lam_peak,
        "lambda_resonance": lam_res,
        "resonance_relative_error": abs(lam_peak - lam_res) / lam_res,
        "T_max": float(values[peak_index]),
        "probe_lambdas": lambdas.tolist(),
        "probe_T": values.tolist(),
    }


def _reference_forward_amplitude_right(run_dir: Path, wavelength: float,
                                       grid: dict[str, Any]) -> float:
    """A+_ref at the right monitor, recomputed from the written reference field
    with the same per-point decomposition the solver uses."""
    reference_dir = run_dir / "reference"
    field_real = _read_matrix_csv(reference_dir / "field_real.csv")
    field_imag = _read_matrix_csv(reference_dir / "field_imag.csv")
    field = field_real + 1j * field_imag
    ny, nx = field.shape
    dx = float(grid["grid"]["dx"])
    k0 = 2.0 * math.pi / wavelength
    k_discrete = math.sin(k0 * dx) / dx
    right_index = int(grid["monitors"]["right_x_index"])
    values = []
    for j in range(ny):
        value = field[j, right_index]
        d_dx = (field[j, min(nx - 1, right_index + 1)] - field[j, max(0, right_index - 1)]) / (2.0 * dx)
        values.append(0.5 * (value - 1j * d_dx / k_discrete))
    return float(np.mean(np.abs(np.asarray(values))))


def f6_volumetric_absorption(
    run_dir: Path,
    wavelength: float,
    epsilon_imag: float,
    grid: dict[str, Any],
) -> dict[str, Any]:
    """A_vol = k0^2 sum_Omega_loss eps'' |E|^2 dx dy / (k_x,bg L_y |A+_ref|^2)."""
    field_real = _read_matrix_csv(run_dir / "field_real.csv")
    field_imag = _read_matrix_csv(run_dir / "field_imag.csv")
    epsilon_imag_grid = _read_matrix_csv(run_dir / "epsilon_imag.csv")
    ny, nx = field_real.shape
    unique_rows = ny - 1  # exclude the duplicate ring row from the integral
    dx = float(grid["grid"]["dx"])
    dy = float(grid["grid"]["dy"])
    k0 = 2.0 * math.pi / wavelength
    loss_mask = epsilon_imag_grid[:unique_rows] > 1.0e-6
    intensity = field_real**2 + field_imag**2
    # Per-node eps'': boundary cells are only partly lossy under area averaging.
    numerator = (k0**2 * (epsilon_imag_grid * intensity)[:unique_rows][loss_mask]).sum() * dx * dy
    ly = unique_rows * dy
    a_plus_ref = _reference_forward_amplitude_right(run_dir, wavelength, grid)
    denominator = k0 * ly * a_plus_ref**2
    return {
        "A_vol": float(numerator / denominator) if denominator > 0.0 else float("nan"),
        "loss_cells": int(loss_mask.sum()),
        "A_plus_ref": a_plus_ref,
        "absorption_1tr": float(read_summary_csv(run_dir / "summary.csv").get("absorption", float("nan"))),
    }


def compute_targets(
    family: str,
    run_dir: Path,
    wavelength: float,
    params: dict[str, float],
    grid: dict[str, Any],
    *,
    probe_runs: list[tuple[float, Path]] | None = None,
) -> dict[str, Any]:
    if family == "F1":
        targets = f1_targets(run_dir, wavelength, params["epsilon_real"])
        targets.update(f1_y_uniformity(run_dir, grid))
        return targets
    if family == "F4":
        if probe_runs:
            return f4_spectrum_targets(probe_runs, params)
        return {}
    summary = read_summary_csv(run_dir / "summary.csv")
    targets = reference_observables(summary)
    if family == "F6":
        targets.update(f6_volumetric_absorption(run_dir, wavelength, params["epsilon_imag"], grid))
    return targets
