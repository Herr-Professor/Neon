"""Cross-check Neon homogeneous-medium fields against an independent ceviche FDFD solve.

Both codes discretize the same scalar TM_z Helmholtz problem with the 5-point
Laplacian, so on an identical grid and source they must agree in the absorber-
free interior once both PMLs are effectively reflectionless. The comparison
therefore controls the three setup differences that made the original
case-A comparison fail (see paper/ceviche_diagnosis.md):

1. Time convention and normalization. Neon solves (lap + k0^2 eps) E = f with
   e^{-i w t}; ceviche fdfd_ez solves (lap + k0^2 eps) E = -i w mu0 J with
   e^{+i w t} (PML stretch 1 - i sigma/(w eps0)). Feeding ceviche J = conj(f)
   gives E_neon = conj(E_ceviche) / (i w mu0) exactly, with no fitted scalar.
2. Source placement. The source line sits outside both PMLs; a source inside
   the PML radiates with an amplitude/phase set by the local stretch, which
   differs between the two PML parameterizations.
3. Absorber strength and comparison region. Neon's PML is configured strong
   enough (24 cells, max_stretch 6) that its reflection is far below the
   tolerance, and the metric is evaluated only in the shared interior that
   excludes both PMLs (plus a one-cell margin) and Neon's Dirichlet ring.

Gate (protocol section 1, item 6 style): relative L2 field error <= 5% in the
shared interior, using the analytic normalization map (no fitted scale).

The shipped case_a_homogeneous config (source at x_index=10, inside its
16-cell, max_stretch=2 PML) is also run and reported as a non-gating
diagnostic, together with the legacy whole-grid metric.

Needs: ceviche importable; a built neon_run (default build/neon_run, only
executed, never rebuilt; override with --neon-binary).

Produces:
- output/validation/ceviche_comparison.png
- output/validation/ceviche_comparison_summary.json
- output/validation/ceviche_crosscheck/ (Neon runs used by the comparison)
"""

from __future__ import annotations

from pathlib import Path
import argparse
import copy
import json
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LIGHT_SPEED = 299792458.0
MU_0 = 4.0e-7 * np.pi  # overwritten by ceviche.constants when available
REL_L2_THRESHOLD = 0.05

# Cross-check geometry: case A enlarged by 8 cells per side so the PML can be
# 24 cells while keeping the same 129 x 49 absorber-free interior extent, with
# the source line 8 cells inside the interior.
CROSSCHECK_PML_CELLS = 24
CROSSCHECK_PML_STRETCH = 6.0
CROSSCHECK_SOURCE_X = 32


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fail(message: str, code: int = 1) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(code)


def load_neon_field(directory: Path) -> np.ndarray:
    real_field = np.loadtxt(directory / "field_real.csv", delimiter=",", dtype=np.float64)
    imag_field = np.loadtxt(directory / "field_imag.csv", delimiter=",", dtype=np.float64)
    if real_field.shape != imag_field.shape:
        fail(f"Neon field files have mismatched shapes: {real_field.shape} vs {imag_field.shape}.")
    return real_field + 1j * imag_field


def load_coordinate_vector(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, dtype=np.float64)


def crosscheck_config(base: dict) -> dict:
    config = copy.deepcopy(base)
    pad = CROSSCHECK_PML_CELLS - int(base["physics"]["absorbing_layer"]["pml"]["cells"])
    config["simulation"]["name"] = "ceviche_crosscheck"
    config["grid"]["nx"] = int(base["grid"]["nx"]) + 2 * pad
    config["grid"]["ny"] = int(base["grid"]["ny"]) + 2 * pad
    pml = config["physics"]["absorbing_layer"]["pml"]
    pml["cells"] = CROSSCHECK_PML_CELLS
    pml["max_stretch"] = CROSSCHECK_PML_STRETCH
    source = config["source"]
    source["x_index"] = CROSSCHECK_SOURCE_X
    source["y_min_index"] = int(base["source"]["y_min_index"]) + pad
    source["y_max_index"] = int(base["source"]["y_max_index"]) + pad
    if "phase_origin_y" in source:
        source["phase_origin_y"] = float(source["phase_origin_y"]) + pad * float(base["grid"]["dy"])
    config.pop("monitors", None)
    return config


def run_neon(binary: Path, config: dict, out_dir: Path, root: Path) -> np.ndarray:
    config = copy.deepcopy(config)
    config["simulation"]["output_directory"] = str(out_dir)
    config["simulation"]["write_vtk"] = False
    config["simulation"]["verbose"] = False
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    result = subprocess.run(
        [str(binary), "--config", str(config_path)], cwd=root, capture_output=True, text=True
    )
    if result.returncode != 0:
        fail(f"neon_run failed for {config_path}:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    field = load_neon_field(out_dir)
    ny, nx = int(config["grid"]["ny"]), int(config["grid"]["nx"])
    if field.shape != (ny, nx):
        fail(f"Expected Neon field shape {(ny, nx)}, found {field.shape}.")
    return field


def solve_ceviche(config: dict, x_coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw ceviche Ez, ceviche Ez mapped to Neon's convention and normalization)."""
    from ceviche import fdfd_ez

    nx, ny = int(config["grid"]["nx"]), int(config["grid"]["ny"])
    dx, dy = float(config["grid"]["dx"]), float(config["grid"]["dy"])
    if abs(dx - dy) > 1.0e-12:
        fail("The ceviche cross-check expects dx == dy.")
    wavelength = float(config["physics"]["wavelength"])
    source = config["source"]
    if float(source.get("incident_angle_deg", 0.0)) != 0.0:
        fail("This comparison supports normal incidence only.")

    # Lengths are passed in the config's units; ceviche treats them as metres.
    # Only k0*dx enters the discrete operator, so the scale is immaterial.
    omega = 2.0 * np.pi * LIGHT_SPEED / wavelength
    k0 = 2.0 * np.pi / wavelength
    pml_cells = int(config["physics"]["absorbing_layer"]["pml"]["cells"])

    neon_source = np.zeros((ny, nx), dtype=np.complex128)
    x_index = int(source["x_index"])
    phase = np.exp(1j * k0 * np.sqrt(float(config["physics"]["background_permittivity"]))
                   * (x_coordinates[x_index] - float(source.get("phase_origin_x", 0.0))))
    neon_source[int(source["y_min_index"]) : int(source["y_max_index"]) + 1, x_index] = (
        float(source["amplitude"]) * phase
    )

    epsilon = np.full((ny, nx), float(config["physics"]["background_permittivity"]), dtype=np.float64)
    # ceviche's array axes are (x, y); passing the [y, x] array swaps the axis
    # labels, which is harmless here because the medium is isotropic and the
    # PML thickness is the same on both axes.
    simulation = fdfd_ez(omega, dx, epsilon, [pml_cells, pml_cells])
    _, _, ceviche_ez = simulation.solve(np.conj(neon_source))
    mapped = np.conj(ceviche_ez) / (1j * omega * MU_0)
    return ceviche_ez, mapped


def interior_metrics(neon: np.ndarray, mapped: np.ndarray, margin: int) -> dict:
    ny, nx = neon.shape
    window = (slice(margin, ny - margin), slice(margin, nx - margin))
    n = neon[window]
    c = mapped[window]
    rel_l2 = float(np.linalg.norm(n - c) / np.linalg.norm(n))
    alpha = np.vdot(c, n) / np.vdot(c, c)
    rel_l2_fit = float(np.linalg.norm(n - alpha * c) / np.linalg.norm(n))
    return {
        "interior_window_rows": [margin, ny - margin - 1],
        "interior_window_cols": [margin, nx - margin - 1],
        "relative_l2_error": rel_l2,
        "relative_l2_error_best_complex_scale": rel_l2_fit,
        "best_complex_scale_magnitude": float(abs(alpha)),
        "best_complex_scale_phase_deg": float(np.degrees(np.angle(alpha))),
        "interior_magnitude_correlation": float(np.corrcoef(np.abs(n).ravel(), np.abs(c).ravel())[0, 1]),
    }


def legacy_metrics(neon: np.ndarray, ceviche_raw: np.ndarray) -> dict:
    """The original whole-grid metric (no convention map, PML regions included)."""
    n = neon / np.sqrt(np.mean(np.abs(neon) ** 2))
    c = ceviche_raw / np.sqrt(np.mean(np.abs(ceviche_raw) ** 2))
    return {
        "legacy_whole_grid_normalized_field_mae": float(np.mean(np.abs(n - c))),
        "legacy_whole_grid_magnitude_correlation": float(
            np.corrcoef(np.abs(n).ravel(), np.abs(c).ravel())[0, 1]
        ),
    }


def make_plot(path: Path, neon: np.ndarray, mapped: np.ndarray, margin: int) -> None:
    ny, nx = neon.shape
    window = (slice(margin, ny - margin), slice(margin, nx - margin))
    neon_mag = np.abs(neon[window])
    ceviche_mag = np.abs(mapped[window])
    diff = np.abs(neon[window] - mapped[window])
    vmax = float(max(neon_mag.max(), ceviche_mag.max()))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    images = [
        axes[0].imshow(neon_mag, origin="lower", cmap="magma", aspect="auto", vmin=0.0, vmax=vmax),
        axes[1].imshow(ceviche_mag, origin="lower", cmap="magma", aspect="auto", vmin=0.0, vmax=vmax),
        axes[2].imshow(diff, origin="lower", cmap="viridis", aspect="auto"),
    ]
    axes[0].set_title("Neon |E| (interior)")
    axes[1].set_title("ceviche |E| mapped (interior)")
    axes[2].set_title("|E_neon - E_ceviche|")
    for axis in axes:
        axis.set_xlabel("x index (interior)")
        axis.set_ylabel("y index (interior)")
    fig.colorbar(images[0], ax=axes[:2], shrink=0.9, label="|E|")
    fig.colorbar(images[2], ax=axes[2], shrink=0.9, label="complex difference")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    global MU_0
    parser = argparse.ArgumentParser(description="Cross-check Neon homogeneous fields against ceviche.")
    parser.add_argument("--neon-binary", type=Path, default=None, help="neon_run executable (default build/neon_run).")
    args = parser.parse_args()

    try:
        import ceviche
        from ceviche.constants import MU_0 as ceviche_mu0
    except Exception:
        print("ceviche is not installed in this environment. Install it with: pip install ceviche")
        raise SystemExit(1)
    if not hasattr(ceviche, "fdfd_ez"):
        fail("The installed ceviche version does not expose fdfd_ez.")
    MU_0 = float(ceviche_mu0)

    root = repo_root()
    binary = args.neon_binary or root / "build/neon_run"
    binary = binary if binary.is_absolute() else root / binary
    if not binary.exists():
        fail(f"neon_run not found at {binary}; build Neon or pass --neon-binary.")

    base_config = json.loads((root / "examples/configs/case_a_homogeneous.json").read_text())
    validation_dir = root / "output/validation"
    work_dir = validation_dir / "ceviche_crosscheck"

    results = {}
    fields = {}
    for label, config in [
        ("crosscheck", crosscheck_config(base_config)),
        ("shipped_case_a_diagnostic", base_config),
    ]:
        out_dir = work_dir / label
        neon = run_neon(binary, config, out_dir, root)
        x_coordinates = load_coordinate_vector(out_dir / "x_coordinates.csv")
        ceviche_raw, mapped = solve_ceviche(config, x_coordinates)
        margin = int(config["physics"]["absorbing_layer"]["pml"]["cells"]) + 1
        pml = config["physics"]["absorbing_layer"]["pml"]
        entry = {
            "grid": [int(config["grid"]["ny"]), int(config["grid"]["nx"])],
            "pml_cells": int(pml["cells"]),
            "pml_max_stretch": float(pml["max_stretch"]),
            "source_x_index": int(config["source"]["x_index"]),
            "source_inside_pml": int(config["source"]["x_index"]) < int(pml["cells"]),
        }
        entry.update(interior_metrics(neon, mapped, margin))
        entry.update(legacy_metrics(neon, ceviche_raw))
        results[label] = entry
        fields[label] = (neon, mapped, margin)

    gate = results["crosscheck"]
    passed = gate["relative_l2_error"] <= REL_L2_THRESHOLD

    plot_path = validation_dir / "ceviche_comparison.png"
    summary_path = validation_dir / "ceviche_comparison_summary.json"
    make_plot(plot_path, *fields["crosscheck"])

    summary = {
        "verdict": "PASS" if passed else "FAIL",
        "gate_metric": "relative_l2_error (crosscheck, shared interior, analytic normalization map, no fit)",
        "threshold": REL_L2_THRESHOLD,
        "relative_l2_error": gate["relative_l2_error"],
        "interior_magnitude_correlation": gate["interior_magnitude_correlation"],
        "cases": results,
        "notes": (
            "Neon (e^{-iwt}, (lap+k^2)E=f) vs ceviche fdfd_ez (e^{+iwt}, (lap+k^2)E=-i w mu0 J) "
            "with J=conj(f) and E_neon = conj(E_cev)/(i w mu0). Metric evaluated only in the interior "
            "excluding both PMLs. The shipped case-A config is reported as a non-gating diagnostic: its "
            "source sits inside a weak (16 cells, stretch 2) PML. See paper/ceviche_diagnosis.md."
        ),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    print("Ceviche homogeneous-field cross-check")
    for label, entry in results.items():
        print(
            f"  {label}: rel L2 = {entry['relative_l2_error']:.3e}"
            f" (best-scale {entry['relative_l2_error_best_complex_scale']:.3e}),"
            f" interior |E| corr = {entry['interior_magnitude_correlation']:.6f},"
            f" legacy corr = {entry['legacy_whole_grid_magnitude_correlation']:.6f}"
        )
    print(f"  Plot: {plot_path.relative_to(root).as_posix()}")
    print(f"  Summary JSON: {summary_path.relative_to(root).as_posix()}")
    if passed:
        print(f"Verdict: PASS (relative L2 {gate['relative_l2_error']:.3e} <= {REL_L2_THRESHOLD}).")
    else:
        print(f"Verdict: FAIL (relative L2 {gate['relative_l2_error']:.3e} > {REL_L2_THRESHOLD}).")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
