"""Compare Neon slab outputs against analytic TMM using legacy and benchmark-facing normalization.

Needs:
- Existing Neon slab outputs in output/case_b_dielectric_slab/ or the dataset fallback.
- The slab config in examples/configs/case_b_dielectric_slab.json if the sweep table omits thickness
  or permittivity columns.
- Homogeneous reference outputs only when the input table stores raw monitor proxies instead of the
  legacy normalized proxy targets.

Produces:
- output/validation/tmm_comparison_summary.csv
- output/validation/tmm_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.benchmark.slab_normalization import (
    benchmark_normalization_from_legacy,
    benchmark_normalization_from_proxies,
)


def fail(message: str, code: int = 1) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(code)


def sanitize(name: str) -> str:
    return "".join(character for character in name.lower() if character.isalnum())


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def match_column(fieldnames: list[str], *aliases: str) -> str | None:
    lookup = {sanitize(name): name for name in fieldnames}
    for alias in aliases:
        key = sanitize(alias)
        if key in lookup:
            return lookup[key]
    return None


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def tmm_single_slab(thickness: float, eps_r: float, wavelength: float) -> tuple[float, float]:
    n0 = 1.0
    n1 = np.sqrt(complex(eps_r, 0.0))
    ns = 1.0
    k0 = 2.0 * np.pi / wavelength
    delta = k0 * n1 * thickness

    q0 = complex(n0, 0.0)
    q1 = complex(n1, 0.0)
    qs = complex(ns, 0.0)

    layer_matrix = np.array(
        [
            [np.cos(delta), 1j * np.sin(delta) / q1],
            [1j * q1 * np.sin(delta), np.cos(delta)],
        ],
        dtype=np.complex128,
    )

    denominator = (
        q0 * layer_matrix[0, 0]
        + q0 * qs * layer_matrix[0, 1]
        + layer_matrix[1, 0]
        + qs * layer_matrix[1, 1]
    )
    reflection = (
        q0 * layer_matrix[0, 0]
        + q0 * qs * layer_matrix[0, 1]
        - layer_matrix[1, 0]
        - qs * layer_matrix[1, 1]
    ) / denominator
    transmission = (2.0 * q0) / denominator

    power_reflection = float(np.abs(reflection) ** 2)
    power_transmission = float(np.real(qs / q0) * np.abs(transmission) ** 2)
    return power_transmission, power_reflection


def load_reference_map(root: Path) -> dict[float, float]:
    reference_csv = root / "output/ai/slab_family_dataset/reference_cases.csv"
    if not reference_csv.exists():
        fail(
            "Missing output/ai/slab_family_dataset/reference_cases.csv. "
            "Run the slab dataset generation workflow first so raw slab monitor proxies can be normalized."
        )

    rows = read_csv_rows(reference_csv)
    if not rows:
        fail(f"{reference_csv} is empty.")

    wavelength_column = match_column(list(rows[0].keys()), "wavelength", "lambda")
    transmission_column = match_column(list(rows[0].keys()), "transmission_proxy", "reference_transmission_proxy")
    if wavelength_column is None or transmission_column is None:
        fail(f"{reference_csv} does not contain wavelength and transmission proxy columns.")

    mapping: dict[float, float] = {}
    for row in rows:
        mapping[round(float(row[wavelength_column]), 12)] = float(row[transmission_column])
    return mapping


def load_default_slab_parameters(root: Path) -> tuple[float, float]:
    config_path = root / "examples/configs/case_b_dielectric_slab.json"
    if not config_path.exists():
        fail(
            "Missing examples/configs/case_b_dielectric_slab.json. "
            "The slab sweep file also lacks thickness/permittivity columns, so the benchmark cannot infer them."
        )

    config = load_json(config_path)
    structures = config.get("structures", [])
    if not structures:
        fail(f"{config_path} does not contain the slab structure needed for the TMM benchmark.")

    slab = structures[0]
    thickness = float(slab["size"][0])
    permittivity = slab.get("permittivity", 1.0)
    if isinstance(permittivity, dict):
        eps_real = float(permittivity.get("real", 1.0))
    else:
        eps_real = float(permittivity)
    return thickness, eps_real


def find_slab_sweep_file(root: Path) -> Path:
    candidates = [
        root / "output/case_b_dielectric_slab/summary.csv",
        root / "output/case_b_dielectric_slab/sweep_summary.csv",
        root / "output/validation/case_b_slab_reference/sweep_summary.csv",
        root / "output/ai/slab_family_dataset/dataset.csv",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        rows = read_csv_rows(candidate)
        if not rows:
            continue
        wavelength_column = match_column(list(rows[0].keys()), "wavelength", "lambda")
        transmission_column = match_column(
            list(rows[0].keys()),
            "benchmark_normalized_transmission",
            "normalized_transmission",
            "transmission_proxy",
            "neon_T",
        )
        reflection_column = match_column(
            list(rows[0].keys()),
            "benchmark_normalized_reflection",
            "normalized_reflection",
            "reflection_proxy",
            "neon_R",
        )
        if wavelength_column is not None and transmission_column is not None and reflection_column is not None:
            return candidate

    fail(
        "Could not find a slab sweep table in output/case_b_dielectric_slab/ or the dataset fallback. "
        "Run ./build/neon_run --config examples/configs/case_b_dielectric_slab.json first."
    )
    return root


def load_neon_slab_rows(root: Path, input_path: Path) -> tuple[list[dict[str, float]], list[str]]:
    rows = read_csv_rows(input_path)
    if not rows:
        fail(f"{input_path} is empty.")

    fieldnames = list(rows[0].keys())
    wavelength_column = match_column(fieldnames, "wavelength", "lambda")
    thickness_column = match_column(fieldnames, "slab_thickness", "thickness")
    eps_column = match_column(fieldnames, "slab_eps_real", "eps_real", "epsilon_real")
    legacy_t_column = match_column(fieldnames, "normalized_transmission", "legacy_neon_T", "neon_T")
    legacy_r_column = match_column(fieldnames, "normalized_reflection", "legacy_neon_R", "neon_R")
    benchmark_t_column = match_column(
        fieldnames,
        "benchmark_normalized_transmission",
        "closure_normalized_transmission",
        "benchmark_neon_T",
    )
    benchmark_r_column = match_column(
        fieldnames,
        "benchmark_normalized_reflection",
        "closure_normalized_reflection",
        "benchmark_neon_R",
    )
    proxy_t_column = match_column(fieldnames, "transmission_proxy", "transmission")
    proxy_r_column = match_column(fieldnames, "reflection_proxy", "reflection")

    if wavelength_column is None:
        fail(f"{input_path} does not contain a wavelength column.")

    default_thickness, default_eps = load_default_slab_parameters(root)
    notes = [f"Loaded slab sweep rows from {input_path.relative_to(root).as_posix()}."]

    reference_map: dict[float, float] | None = None
    if legacy_t_column is None or legacy_r_column is None:
        if proxy_t_column is None or proxy_r_column is None:
            fail(
                f"{input_path} does not contain legacy normalized transmission/reflection columns "
                "or raw transmission_proxy/reflection_proxy columns."
            )
        reference_map = load_reference_map(root)
        notes.append(
            "Legacy proxy-normalized coefficients were reconstructed with "
            "output/ai/slab_family_dataset/reference_cases.csv."
        )

    parsed_rows: list[dict[str, float]] = []
    for row in rows:
        wavelength = float(row[wavelength_column])
        thickness = float(row[thickness_column]) if thickness_column is not None else default_thickness
        eps_real = float(row[eps_column]) if eps_column is not None else default_eps

        if legacy_t_column is not None and legacy_r_column is not None:
            legacy_t = float(row[legacy_t_column])
            legacy_r = float(row[legacy_r_column])
        else:
            key = round(wavelength, 12)
            if reference_map is None or key not in reference_map:
                fail(
                    f"Could not find a matching reference transmission proxy for wavelength {wavelength} in "
                    "output/ai/slab_family_dataset/reference_cases.csv."
                )
            reference_transmission = reference_map[key]
            legacy_t = float(row[proxy_t_column]) / reference_transmission
            legacy_r = float(row[proxy_r_column]) / reference_transmission

        if benchmark_t_column is not None and benchmark_r_column is not None:
            benchmark_t = float(row[benchmark_t_column])
            benchmark_r = float(row[benchmark_r_column])
        elif proxy_t_column is not None and proxy_r_column is not None:
            benchmark_metrics = benchmark_normalization_from_proxies(
                float(row[proxy_t_column]),
                float(row[proxy_r_column]),
            )
            benchmark_t = benchmark_metrics["benchmark_normalized_transmission"]
            benchmark_r = benchmark_metrics["benchmark_normalized_reflection"]
            if "Benchmark-facing coefficients were reconstructed from raw transmission/reflection proxies." not in notes:
                notes.append(
                    "Benchmark-facing coefficients were reconstructed from raw transmission/reflection proxies."
                )
        else:
            benchmark_metrics = benchmark_normalization_from_legacy(legacy_t, legacy_r)
            benchmark_t = benchmark_metrics["benchmark_normalized_transmission"]
            benchmark_r = benchmark_metrics["benchmark_normalized_reflection"]
            if "Benchmark-facing coefficients were reconstructed from the legacy normalized pair." not in notes:
                notes.append(
                    "Benchmark-facing coefficients were reconstructed from the legacy normalized pair."
                )

        parsed_rows.append(
            {
                "wavelength": wavelength,
                "thickness": thickness,
                "eps_real": eps_real,
                "legacy_neon_T": legacy_t,
                "legacy_neon_R": legacy_r,
                "benchmark_neon_T": benchmark_t,
                "benchmark_neon_R": benchmark_r,
            }
        )

    return parsed_rows, notes


def bias_interpretation(mean_signed_delta: float, mean_absolute_delta: float, label: str) -> str:
    if mean_absolute_delta <= 1.0e-12:
        return f"{label}: negligible signed bias"
    direction = "positive" if mean_signed_delta > 0.0 else "negative"
    dominance_ratio = abs(mean_signed_delta) / mean_absolute_delta
    if dominance_ratio >= 0.75:
        return f"{label}: consistent {direction} bias, likely normalization/proxy offset"
    return f"{label}: mixed-sign discrepancy, not dominated by a uniform proxy offset"


def compute_metric_block(summary_rows: list[dict[str, float]], prefix: str) -> dict[str, Any]:
    delta_t = np.asarray([row[f"{prefix}_delta_T"] for row in summary_rows], dtype=np.float64)
    delta_r = np.asarray([row[f"{prefix}_delta_R"] for row in summary_rows], dtype=np.float64)
    abs_delta_t = np.abs(delta_t)
    abs_delta_r = np.abs(delta_r)
    mean_abs_delta_t = float(np.mean(abs_delta_t))
    mean_abs_delta_r = float(np.mean(abs_delta_r))
    mean_signed_delta_t = float(np.mean(delta_t))
    mean_signed_delta_r = float(np.mean(delta_r))
    max_abs_delta_t = float(np.max(abs_delta_t))
    max_abs_delta_r = float(np.max(abs_delta_r))
    transmission_bias_note = bias_interpretation(mean_signed_delta_t, mean_abs_delta_t, "Transmission")
    reflection_bias_note = bias_interpretation(mean_signed_delta_r, mean_abs_delta_r, "Reflection")
    verdict = "PASS" if mean_abs_delta_t < 0.05 and mean_abs_delta_r < 0.05 else "FAIL"
    if verdict == "PASS":
        interpretation = "meets the current slab benchmark tolerance"
    elif "likely normalization/proxy offset" in (transmission_bias_note + reflection_bias_note):
        interpretation = "likely normalization/proxy offset rather than direct solver scatter"
    else:
        interpretation = "discrepancy not explained by a uniform proxy offset alone"
    return {
        "mean_abs_delta_T": mean_abs_delta_t,
        "mean_abs_delta_R": mean_abs_delta_r,
        "mean_signed_delta_T": mean_signed_delta_t,
        "mean_signed_delta_R": mean_signed_delta_r,
        "max_abs_delta_T": max_abs_delta_t,
        "max_abs_delta_R": max_abs_delta_r,
        "transmission_bias_note": transmission_bias_note,
        "reflection_bias_note": reflection_bias_note,
        "bias_interpretation": f"{transmission_bias_note}; {reflection_bias_note}",
        "verdict": verdict,
        "verdict_interpretation": interpretation,
    }


def write_summary_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "wavelength",
        "thickness",
        "eps_real",
        "legacy_neon_T",
        "legacy_neon_R",
        "benchmark_neon_T",
        "benchmark_neon_R",
        "tmm_T",
        "tmm_R",
        "legacy_delta_T",
        "legacy_delta_R",
        "benchmark_delta_T",
        "benchmark_delta_R",
        "legacy_mean_signed_delta_T",
        "legacy_mean_signed_delta_R",
        "legacy_bias_interpretation",
        "benchmark_mean_signed_delta_T",
        "benchmark_mean_signed_delta_R",
        "benchmark_bias_interpretation",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_parity_plot(path: Path, summary_rows: list[dict[str, float]]) -> None:
    wavelengths = np.asarray([row["wavelength"] for row in summary_rows], dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    panels = [
        (axes[0, 0], "legacy_neon_T", "tmm_T", "Legacy Transmission"),
        (axes[0, 1], "legacy_neon_R", "tmm_R", "Legacy Reflection"),
        (axes[1, 0], "benchmark_neon_T", "tmm_T", "Benchmark Transmission"),
        (axes[1, 1], "benchmark_neon_R", "tmm_R", "Benchmark Reflection"),
    ]
    for axis, neon_key, tmm_key, label in panels:
        x_values = np.asarray([row[neon_key] for row in summary_rows], dtype=np.float64)
        y_values = np.asarray([row[tmm_key] for row in summary_rows], dtype=np.float64)
        lower = float(min(np.min(x_values), np.min(y_values)))
        upper = float(max(np.max(x_values), np.max(y_values)))
        axis.scatter(x_values, y_values, c=wavelengths, cmap="viridis", s=55, edgecolors="black", linewidths=0.4)
        axis.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1.0)
        axis.set_xlabel(f"Neon {label}")
        axis.set_ylabel(f"TMM {label.split()[-1]}")
        axis.set_title(label)
        axis.grid(alpha=0.25)

    color_bar = fig.colorbar(axes[0, 0].collections[0], ax=axes, shrink=0.92)
    color_bar.set_label("Wavelength")
    fig.suptitle("Neon vs analytic TMM for the dielectric slab sweep")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def print_metric_block(title: str, metrics: dict[str, Any]) -> None:
    print(title)
    print(f"  Mean |delta_T|: {metrics['mean_abs_delta_T']:.6f}")
    print(f"  Mean |delta_R|: {metrics['mean_abs_delta_R']:.6f}")
    print(f"  Mean signed delta_T: {metrics['mean_signed_delta_T']:.6f}")
    print(f"  Mean signed delta_R: {metrics['mean_signed_delta_R']:.6f}")
    print(f"  Max  |delta_T|: {metrics['max_abs_delta_T']:.6f}")
    print(f"  Max  |delta_R|: {metrics['max_abs_delta_R']:.6f}")
    print(f"  Bias interpretation: {metrics['bias_interpretation']}")
    if metrics["verdict"] == "PASS":
        print("  Verdict: PASS")
    else:
        print(
            "  Verdict: FAIL "
            f"(expected mean |delta_T| < 0.05 and mean |delta_R| < 0.05; {metrics['verdict_interpretation']})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Neon slab sweep outputs against an analytic TMM solution."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Optional path to the slab sweep CSV. Defaults to the repository slab-sweep outputs.",
    )
    args = parser.parse_args()

    root = repo_root()
    input_path = Path(args.input) if args.input else find_slab_sweep_file(root)
    if not input_path.is_absolute():
        input_path = root / input_path
    if not input_path.exists():
        fail(
            f"Missing slab sweep input at {input_path}. "
            "Run ./build/neon_run --config examples/configs/case_b_dielectric_slab.json first."
        )

    neon_rows, load_notes = load_neon_slab_rows(root, input_path)

    summary_rows: list[dict[str, float]] = []
    for row in neon_rows:
        tmm_t, tmm_r = tmm_single_slab(row["thickness"], row["eps_real"], row["wavelength"])
        summary_rows.append(
            {
                "wavelength": row["wavelength"],
                "thickness": row["thickness"],
                "eps_real": row["eps_real"],
                "legacy_neon_T": row["legacy_neon_T"],
                "legacy_neon_R": row["legacy_neon_R"],
                "benchmark_neon_T": row["benchmark_neon_T"],
                "benchmark_neon_R": row["benchmark_neon_R"],
                "tmm_T": tmm_t,
                "tmm_R": tmm_r,
                "legacy_delta_T": row["legacy_neon_T"] - tmm_t,
                "legacy_delta_R": row["legacy_neon_R"] - tmm_r,
                "benchmark_delta_T": row["benchmark_neon_T"] - tmm_t,
                "benchmark_delta_R": row["benchmark_neon_R"] - tmm_r,
            }
        )

    legacy_metrics = compute_metric_block(summary_rows, "legacy")
    benchmark_metrics = compute_metric_block(summary_rows, "benchmark")

    for row in summary_rows:
        row["legacy_mean_signed_delta_T"] = legacy_metrics["mean_signed_delta_T"]
        row["legacy_mean_signed_delta_R"] = legacy_metrics["mean_signed_delta_R"]
        row["legacy_bias_interpretation"] = legacy_metrics["bias_interpretation"]
        row["benchmark_mean_signed_delta_T"] = benchmark_metrics["mean_signed_delta_T"]
        row["benchmark_mean_signed_delta_R"] = benchmark_metrics["mean_signed_delta_R"]
        row["benchmark_bias_interpretation"] = benchmark_metrics["bias_interpretation"]

    validation_dir = root / "output/validation"
    summary_path = validation_dir / "tmm_comparison_summary.csv"
    plot_path = validation_dir / "tmm_comparison.png"

    write_summary_csv(summary_path, summary_rows)
    make_parity_plot(plot_path, summary_rows)

    for note in load_notes:
        print(note)
    print("Note: legacy quantities remain homogeneous-reference-normalized monitor proxies.")
    print(
        "Note: benchmark-facing quantities closure-normalize the coupled transmission/reflection proxy pair "
        "for the current lossless scalar slab benchmark. They are not rigorous full-vector power coefficients."
    )
    print_metric_block("Legacy proxy-normalized comparison", legacy_metrics)
    print_metric_block("Benchmark-facing comparison", benchmark_metrics)
    print("Improvement summary")
    print(
        f"  Mean |delta_T| reduction: "
        f"{legacy_metrics['mean_abs_delta_T'] - benchmark_metrics['mean_abs_delta_T']:.6f}"
    )
    print(
        f"  Mean |delta_R| reduction: "
        f"{legacy_metrics['mean_abs_delta_R'] - benchmark_metrics['mean_abs_delta_R']:.6f}"
    )
    print(f"  Summary CSV: {summary_path.relative_to(root).as_posix()}")
    print(f"  Parity plot: {plot_path.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
