#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path


def run_case(binary: Path, config_path: Path) -> None:
    subprocess.run([str(binary), "--config", str(config_path)], check=True)


def read_summary(path: Path) -> dict[str, float]:
    with path.open() as handle:
        reader = csv.DictReader(handle)
        return {row["metric"]: float(row["value"]) for row in reader}


def read_centerline(path: Path) -> list[dict[str, float]]:
    with path.open() as handle:
        reader = csv.DictReader(handle)
        return [{key: float(value) for key, value in row.items()} for row in reader]


def unwrap_phases(phases: list[float]) -> list[float]:
    if not phases:
        return []

    out = [phases[0]]
    for phase in phases[1:]:
        value = phase
        while value - out[-1] > math.pi:
            value -= 2.0 * math.pi
        while value - out[-1] < -math.pi:
            value += 2.0 * math.pi
        out.append(value)
    return out


def clone_config(config: dict) -> dict:
    return json.loads(json.dumps(config))


def write_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))


def relative_l2(a: list[float], b: list[float]) -> float:
    numerator = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    denominator = math.sqrt(sum(y * y for y in b))
    return numerator / max(denominator, 1.0e-20)


def subset_intensity(centerline: list[dict[str, float]], start_fraction: float, end_fraction: float) -> list[float]:
    n = len(centerline)
    i0 = max(0, int(start_fraction * n))
    i1 = min(n, int(end_fraction * n))
    return [row["intensity"] for row in centerline[i0:i1]]


def configure_output(config: dict, name: str, output_directory: Path, *, write_vtk: bool = False) -> None:
    config["simulation"]["name"] = name
    config["simulation"]["output_directory"] = str(output_directory)
    config["simulation"]["write_vtk"] = write_vtk


def set_absorber_mode(config: dict, mode: str) -> None:
    config["physics"]["absorbing_layer"]["enabled"] = mode != "none"
    config["physics"]["absorbing_layer"]["mode"] = mode


def disable_sweep(config: dict) -> None:
    if "sweep" in config:
        config["sweep"]["enabled"] = False
        config["sweep"]["wavelengths"] = []


def measured_wavenumber(centerline: list[dict[str, float]], i0: int, i1: int) -> float:
    phases = unwrap_phases([row["phase"] for row in centerline])
    return (phases[i1] - phases[i0]) / (centerline[i1]["position"] - centerline[i0]["position"])


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: validate_suite.py <build-dir>")
        return 1

    build_dir = Path(sys.argv[1]).resolve()
    repo_dir = Path(__file__).resolve().parents[2]
    binary = build_dir / "neon_run"
    validation_dir = repo_dir / "output" / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str | float]] = []

    # Homogeneous benchmark: PML vs legacy sponge.
    homogeneous_base_path = repo_dir / "examples" / "configs" / "case_a_homogeneous.json"
    homogeneous_base = json.loads(homogeneous_base_path.read_text())

    homogeneous_pml = clone_config(homogeneous_base)
    configure_output(
        homogeneous_pml,
        "validation_case_a_pml",
        validation_dir / "case_a_homogeneous_pml",
        write_vtk=False,
    )
    set_absorber_mode(homogeneous_pml, "pml")
    homogeneous_pml_path = validation_dir / "case_a_homogeneous_pml.json"
    write_config(homogeneous_pml_path, homogeneous_pml)
    run_case(binary, homogeneous_pml_path)

    homogeneous_sponge = clone_config(homogeneous_base)
    configure_output(
        homogeneous_sponge,
        "validation_case_a_sponge",
        validation_dir / "case_a_homogeneous_sponge",
        write_vtk=False,
    )
    set_absorber_mode(homogeneous_sponge, "sponge")
    homogeneous_sponge_path = validation_dir / "case_a_homogeneous_sponge.json"
    write_config(homogeneous_sponge_path, homogeneous_sponge)
    run_case(binary, homogeneous_sponge_path)

    pml_summary = read_summary(validation_dir / "case_a_homogeneous_pml" / "summary.csv")
    sponge_summary = read_summary(validation_dir / "case_a_homogeneous_sponge" / "summary.csv")
    pml_centerline = read_centerline(validation_dir / "case_a_homogeneous_pml" / "centerline.csv")

    wavelength = float(homogeneous_base["physics"]["wavelength"])
    eps_bg = float(homogeneous_base["physics"]["background_permittivity"])
    expected_k = 2.0 * math.pi * math.sqrt(eps_bg) / wavelength
    measured_k = measured_wavenumber(pml_centerline, 40, 110)

    homogeneous_ok = (
        pml_summary["left_reflection_ratio"] < sponge_summary["left_reflection_ratio"]
        and pml_summary["right_backscatter_ratio"] < sponge_summary["right_backscatter_ratio"]
        and abs(measured_k - expected_k) < 1.0
    )

    summary_rows.extend(
        [
            {
                "scenario": "homogeneous",
                "mode": "pml",
                "pml_cells": homogeneous_pml["physics"]["absorbing_layer"]["pml"]["cells"],
                "left_reflection_ratio": pml_summary["left_reflection_ratio"],
                "right_backscatter_ratio": pml_summary["right_backscatter_ratio"],
            },
            {
                "scenario": "homogeneous",
                "mode": "sponge",
                "pml_cells": "",
                "left_reflection_ratio": sponge_summary["left_reflection_ratio"],
                "right_backscatter_ratio": sponge_summary["right_backscatter_ratio"],
            },
        ]
    )

    # Thickness sensitivity for the homogeneous PML.
    thickness_results: list[tuple[int, float, float]] = []
    for cells in [10, 14, 18]:
        config = clone_config(homogeneous_base)
        configure_output(
            config,
            f"validation_case_a_pml_cells_{cells}",
            validation_dir / f"case_a_pml_cells_{cells}",
            write_vtk=False,
        )
        set_absorber_mode(config, "pml")
        config["physics"]["absorbing_layer"]["pml"]["cells"] = cells
        config_path = validation_dir / f"case_a_pml_cells_{cells}.json"
        write_config(config_path, config)
        run_case(binary, config_path)
        summary = read_summary(validation_dir / f"case_a_pml_cells_{cells}" / "summary.csv")
        thickness_results.append(
            (cells, summary["left_reflection_ratio"], summary["right_backscatter_ratio"])
        )
        summary_rows.append(
            {
                "scenario": "homogeneous_thickness",
                "mode": "pml",
                "pml_cells": cells,
                "left_reflection_ratio": summary["left_reflection_ratio"],
                "right_backscatter_ratio": summary["right_backscatter_ratio"],
            }
        )

    thickness_ok = (
        all(math.isfinite(left) and math.isfinite(right) for _, left, right in thickness_results)
        and thickness_results[-1][1] <= thickness_results[0][1] * 1.05
    )

    # Slab benchmark: compare two PML thicknesses to check interior-field stability.
    slab_base_path = repo_dir / "examples" / "configs" / "case_b_dielectric_slab.json"
    slab_base = json.loads(slab_base_path.read_text())

    slab_pml = clone_config(slab_base)
    configure_output(
        slab_pml,
        "validation_case_b_pml",
        validation_dir / "case_b_dielectric_slab_pml",
        write_vtk=False,
    )
    disable_sweep(slab_pml)
    set_absorber_mode(slab_pml, "pml")
    slab_pml_path = validation_dir / "case_b_dielectric_slab_pml.json"
    write_config(slab_pml_path, slab_pml)
    run_case(binary, slab_pml_path)

    slab_pml_thick = clone_config(slab_base)
    configure_output(
        slab_pml_thick,
        "validation_case_b_pml_thick",
        validation_dir / "case_b_dielectric_slab_pml_thick",
        write_vtk=False,
    )
    disable_sweep(slab_pml_thick)
    set_absorber_mode(slab_pml_thick, "pml")
    slab_pml_thick["physics"]["absorbing_layer"]["pml"]["cells"] = 20
    slab_pml_thick_path = validation_dir / "case_b_dielectric_slab_pml_thick.json"
    write_config(slab_pml_thick_path, slab_pml_thick)
    run_case(binary, slab_pml_thick_path)

    slab_pml_summary = read_summary(validation_dir / "case_b_dielectric_slab_pml" / "summary.csv")
    slab_pml_thick_summary = read_summary(
        validation_dir / "case_b_dielectric_slab_pml_thick" / "summary.csv"
    )
    slab_pml_centerline = read_centerline(validation_dir / "case_b_dielectric_slab_pml" / "centerline.csv")
    slab_pml_thick_centerline = read_centerline(
        validation_dir / "case_b_dielectric_slab_pml_thick" / "centerline.csv"
    )

    slab_pml_interior = subset_intensity(slab_pml_centerline, 0.25, 0.75)
    slab_pml_thick_interior = subset_intensity(slab_pml_thick_centerline, 0.25, 0.75)
    slab_relative_difference = relative_l2(slab_pml_thick_interior, slab_pml_interior)

    slab_ok = (
        slab_relative_difference < 0.3
        and slab_pml_summary["max_intensity"] > 0.0
        and slab_pml_thick_summary["max_intensity"] > 0.0
    )

    summary_rows.extend(
        [
            {
                "scenario": "slab_single_wavelength",
                "mode": "pml",
                "pml_cells": slab_pml["physics"]["absorbing_layer"]["pml"]["cells"],
                "left_reflection_ratio": slab_pml_summary["left_reflection_ratio"],
                "right_backscatter_ratio": slab_pml_summary["right_backscatter_ratio"],
            },
            {
                "scenario": "slab_single_wavelength",
                "mode": "pml",
                "pml_cells": slab_pml_thick["physics"]["absorbing_layer"]["pml"]["cells"],
                "left_reflection_ratio": slab_pml_thick_summary["left_reflection_ratio"],
                "right_backscatter_ratio": slab_pml_thick_summary["right_backscatter_ratio"],
            },
        ]
    )

    with (validation_dir / "pml_validation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "mode",
                "pml_cells",
                "left_reflection_ratio",
                "right_backscatter_ratio",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Validation summary")
    print(f"  homogeneous expected k: {expected_k:.4f}")
    print(f"  homogeneous measured k (PML): {measured_k:.4f}")
    print(
        "  homogeneous left reflection ratio: "
        f"sponge={sponge_summary['left_reflection_ratio']:.6f}, "
        f"pml={pml_summary['left_reflection_ratio']:.6f}"
    )
    print(
        "  homogeneous right backscatter ratio: "
        f"sponge={sponge_summary['right_backscatter_ratio']:.6f}, "
        f"pml={pml_summary['right_backscatter_ratio']:.6f}"
    )
    print("  PML thickness study (cells -> left reflection ratio):")
    for cells, left_ratio, _ in thickness_results:
        print(f"    {cells}: {left_ratio:.6f}")
    print(
        "  slab interior relative intensity difference "
        f"(PML {slab_pml['physics']['absorbing_layer']['pml']['cells']} vs "
        f"{slab_pml_thick['physics']['absorbing_layer']['pml']['cells']} cells): "
        f"{slab_relative_difference:.4f}"
    )
    print(f"  homogeneous comparison passes: {homogeneous_ok}")
    print(f"  PML thickness sensitivity passes: {thickness_ok}")
    print(f"  slab interior-behavior check passes: {slab_ok}")

    return 0 if homogeneous_ok and thickness_ok and slab_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
