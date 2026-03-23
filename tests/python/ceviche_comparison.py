"""Cross-check Neon homogeneous propagation fields against a ceviche FDFD solve.

Needs:
- ceviche importable in the active Python environment.
- examples/configs/case_a_homogeneous.json
- output/case_a_homogeneous/field_real.csv
- output/case_a_homogeneous/field_imag.csv

Produces:
- output/validation/ceviche_comparison.png
- output/validation/ceviche_comparison_summary.json
"""

from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LIGHT_SPEED = 299792458.0


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fail(message: str, code: int = 1) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(code)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_coordinate_vector(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, dtype=np.float64)


def load_neon_field(real_path: Path, imag_path: Path) -> np.ndarray:
    real_field = np.loadtxt(real_path, delimiter=",", dtype=np.float64)
    imag_field = np.loadtxt(imag_path, delimiter=",", dtype=np.float64)
    if real_field.shape != imag_field.shape:
        fail(f"Neon field files have mismatched shapes: {real_field.shape} vs {imag_field.shape}.")
    return real_field + 1j * imag_field


def crop_to_common_shape(neon_field: np.ndarray, ceviche_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_rows = min(neon_field.shape[0], ceviche_field.shape[0])
    target_cols = min(neon_field.shape[1], ceviche_field.shape[1])

    def center_crop(field: np.ndarray) -> np.ndarray:
        start_row = (field.shape[0] - target_rows) // 2
        start_col = (field.shape[1] - target_cols) // 2
        return field[start_row : start_row + target_rows, start_col : start_col + target_cols]

    return center_crop(neon_field), center_crop(ceviche_field)


def normalize_rms(field: np.ndarray) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(np.abs(field) ** 2)))
    if rms <= 1.0e-30:
        fail("Encountered a near-zero RMS field during normalization.")
    return field / rms, rms


def make_plot(path: Path, neon_mag: np.ndarray, ceviche_mag: np.ndarray, diff_mag: np.ndarray) -> None:
    vmax = float(max(np.max(neon_mag), np.max(ceviche_mag)))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    images = [
        axes[0].imshow(neon_mag, origin="lower", cmap="magma", aspect="auto", vmin=0.0, vmax=vmax),
        axes[1].imshow(ceviche_mag, origin="lower", cmap="magma", aspect="auto", vmin=0.0, vmax=vmax),
        axes[2].imshow(diff_mag, origin="lower", cmap="viridis", aspect="auto"),
    ]
    axes[0].set_title("Neon |E|")
    axes[1].set_title("Ceviche |E|")
    axes[2].set_title("| |Neon| - |Ceviche| |")
    for axis in axes:
        axis.set_xlabel("x index")
        axis.set_ylabel("y index")
    fig.colorbar(images[0], ax=axes[:2], shrink=0.9, label="Normalized magnitude")
    fig.colorbar(images[2], ax=axes[2], shrink=0.9, label="Magnitude difference")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check Neon homogeneous fields against ceviche.")
    parser.parse_args()

    try:
        import ceviche
    except Exception:
        print("ceviche is not installed in this environment.")
        print("Install it with:")
        print("  pip install ceviche")
        raise SystemExit(1)

    if not hasattr(ceviche, "fdfd_ez"):
        print("The installed ceviche version does not expose fdfd_ez.")
        print("This validation requires an Ez-to-Ez comparison to match Neon's scalar formulation.")
        print("Upgrade or change the ceviche installation, then re-run this script.")
        raise SystemExit(1)

    from ceviche import fdfd_ez

    root = repo_root()
    config_path = root / "examples/configs/case_a_homogeneous.json"
    real_path = root / "output/case_a_homogeneous/field_real.csv"
    imag_path = root / "output/case_a_homogeneous/field_imag.csv"
    x_path = root / "output/case_a_homogeneous/x_coordinates.csv"
    y_path = root / "output/case_a_homogeneous/y_coordinates.csv"

    missing = [path for path in [config_path, real_path, imag_path, x_path, y_path] if not path.exists()]
    if missing:
        fail(
            "Missing homogeneous-case inputs: "
            + ", ".join(path.relative_to(root).as_posix() for path in missing)
            + ". Run ./build/neon_run --config examples/configs/case_a_homogeneous.json first."
        )

    config = load_json(config_path)
    nx = int(config["grid"]["nx"])
    ny = int(config["grid"]["ny"])
    dx = float(config["grid"]["dx"])
    dy = float(config["grid"]["dy"])
    if abs(dx - dy) > 1.0e-12:
        fail("The ceviche cross-check currently expects dx == dy.")

    wavelength = float(config["physics"]["wavelength"])
    background_permittivity = float(config["physics"]["background_permittivity"])
    pml_cells = int(config["physics"]["absorbing_layer"]["pml"]["cells"])
    source = config["source"]
    if float(source.get("incident_angle_deg", 0.0)) != 0.0:
        fail("This comparison currently supports normal incidence only.")

    x_coordinates = load_coordinate_vector(x_path)
    y_coordinates = load_coordinate_vector(y_path)
    if x_coordinates.shape[0] != nx or y_coordinates.shape[0] != ny:
        fail("Coordinate vector lengths do not match the grid dimensions in case_a_homogeneous.json.")

    neon_field = load_neon_field(real_path, imag_path)
    if neon_field.shape != (ny, nx):
        fail(f"Expected Neon field shape {(ny, nx)}, found {neon_field.shape}.")

    omega = 2.0 * np.pi * LIGHT_SPEED / wavelength
    epsilon = np.full((ny, nx), background_permittivity, dtype=np.float64)
    simulation = fdfd_ez(omega, dx, epsilon, [pml_cells, pml_cells])

    source_grid = np.zeros((ny, nx), dtype=np.complex128)
    x_index = int(source["x_index"])
    y_min = int(source["y_min_index"])
    y_max = int(source["y_max_index"])
    phase_origin_x = float(source.get("phase_origin_x", 0.0))
    amplitude = float(source["amplitude"])
    k0 = 2.0 * np.pi / wavelength
    line_phase = np.exp(1j * k0 * (x_coordinates[x_index] - phase_origin_x))
    source_grid[y_min : y_max + 1, x_index] = amplitude * line_phase

    _, _, ceviche_ez = simulation.solve(source_grid)

    neon_cropped, ceviche_cropped = crop_to_common_shape(neon_field, ceviche_ez)
    neon_normalized, neon_rms = normalize_rms(neon_cropped)
    ceviche_normalized, ceviche_rms = normalize_rms(ceviche_cropped)

    normalized_field_mae = float(np.mean(np.abs(neon_normalized - ceviche_normalized)))
    field_magnitude_correlation = float(
        np.corrcoef(np.abs(neon_normalized).ravel(), np.abs(ceviche_normalized).ravel())[0, 1]
    )

    validation_dir = root / "output/validation"
    plot_path = validation_dir / "ceviche_comparison.png"
    summary_path = validation_dir / "ceviche_comparison_summary.json"

    neon_mag = np.abs(neon_normalized)
    ceviche_mag = np.abs(ceviche_normalized)
    diff_mag = np.abs(neon_mag - ceviche_mag)
    make_plot(plot_path, neon_mag, ceviche_mag, diff_mag)

    notes = (
        "Compared Neon Ez scalar output against ceviche fdfd_ez Ez on the same stored [y, x] field layout. "
        "This removes the earlier Hz/Ez methodology mismatch. If the grids do not match exactly, the script center-crops to the shared interior."
    )
    summary = {
        "normalized_field_mae": normalized_field_mae,
        "field_magnitude_correlation": field_magnitude_correlation,
        "neon_rms": neon_rms,
        "ceviche_rms": ceviche_rms,
        "notes": notes,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    print("Ceviche homogeneous-field comparison")
    print(f"  Normalized field MAE: {normalized_field_mae:.6f}")
    print(f"  Field magnitude correlation: {field_magnitude_correlation:.6f}")
    print(f"  Plot: {plot_path.relative_to(root).as_posix()}")
    print(f"  Summary JSON: {summary_path.relative_to(root).as_posix()}")

    if field_magnitude_correlation > 0.95:
        print("Verdict: PASS")
    else:
        print(f"Verdict: FAIL (expected correlation > 0.95, got {field_magnitude_correlation:.6f}).")


if __name__ == "__main__":
    main()
