from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai.benchmark.slab_normalization import (
    BENCHMARK_SCALAR_TARGET_COLUMNS,
    LEGACY_SCALAR_TARGET_COLUMNS,
    benchmark_normalization_from_proxies,
    target_set_registry,
)
from ai.utils import (
    ensure_directory,
    format_float_tag,
    load_json,
    read_summary_csv,
    resolve_repo_path,
    run_neon,
    safe_ratio,
    write_csv_rows,
    write_json,
)

FEATURE_COLUMNS = ["thickness", "epsilon_real", "wavelength"]
TARGET_COLUMNS = list(LEGACY_SCALAR_TARGET_COLUMNS)


@dataclass(frozen=True)
class ParameterRange:
    min_value: float
    max_value: float


@dataclass(frozen=True)
class SlabDesign:
    design_id: str
    split: str
    thickness: float
    epsilon_real: float


@dataclass(frozen=True)
class SlabFamilySpec:
    dataset_name: str
    base_case_config: Path
    output_directory: Path
    seed: int
    num_designs: int
    wavelengths: list[float]
    thickness: ParameterRange
    epsilon_real: ParameterRange
    epsilon_imag: float
    split: dict[str, float]
    overwrite_output: bool
    write_vtk: bool


def load_slab_family_spec(config_path: Path, repo_root: Path) -> SlabFamilySpec:
    payload = load_json(config_path)
    output_directory = resolve_repo_path(repo_root, payload["output_directory"])
    wavelengths_config = payload["wavelengths"]
    if "values" in wavelengths_config:
        wavelengths = [float(value) for value in wavelengths_config["values"]]
    else:
        wavelengths = list(
            np.linspace(
                float(wavelengths_config["min"]),
                float(wavelengths_config["max"]),
                int(wavelengths_config["count"]),
            )
        )

    parameters = payload["parameters"]
    return SlabFamilySpec(
        dataset_name=payload["dataset_name"],
        base_case_config=resolve_repo_path(repo_root, payload["base_case_config"]),
        output_directory=output_directory,
        seed=int(payload.get("seed", 0)),
        num_designs=int(payload["num_designs"]),
        wavelengths=wavelengths,
        thickness=ParameterRange(
            min_value=float(parameters["thickness"]["min"]),
            max_value=float(parameters["thickness"]["max"]),
        ),
        epsilon_real=ParameterRange(
            min_value=float(parameters["epsilon_real"]["min"]),
            max_value=float(parameters["epsilon_real"]["max"]),
        ),
        epsilon_imag=float(parameters.get("epsilon_imag", 0.0)),
        split={key: float(value) for key, value in payload["split"].items()},
        overwrite_output=bool(payload.get("overwrite_output", False)),
        write_vtk=bool(payload.get("write_vtk", False)),
    )


def generate_slab_family_dataset(spec: SlabFamilySpec, repo_root: Path, build_dir: Path) -> dict[str, Any]:
    ensure_directory(spec.output_directory, overwrite=spec.overwrite_output)
    generated_configs_dir = spec.output_directory / "generated_configs"
    reference_dir = spec.output_directory / "reference_cases"
    case_root_dir = spec.output_directory / "cases"
    ensure_directory(generated_configs_dir)
    ensure_directory(reference_dir)
    ensure_directory(case_root_dir)

    base_case = load_json(spec.base_case_config)
    _validate_base_case(base_case, spec.base_case_config)
    binary = build_dir / "neon_run"

    designs = _sample_designs(spec)
    design_rows = [
        {
            "design_id": design.design_id,
            "split": design.split,
            "thickness": design.thickness,
            "epsilon_real": design.epsilon_real,
            "epsilon_imag": spec.epsilon_imag,
        }
        for design in designs
    ]
    write_csv_rows(
        spec.output_directory / "designs.csv",
        ["design_id", "split", "thickness", "epsilon_real", "epsilon_imag"],
        design_rows,
    )

    reference_cache: dict[str, dict[str, Any]] = {}
    reference_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []

    for wavelength in spec.wavelengths:
        reference = _run_reference_case(
            base_case=base_case,
            wavelength=wavelength,
            binary=binary,
            generated_configs_dir=generated_configs_dir,
            output_root=reference_dir,
            write_vtk=spec.write_vtk,
            repo_root=repo_root,
        )
        reference_cache[_wavelength_key(wavelength)] = reference
        reference_rows.append(
            {
                "wavelength": wavelength,
                "summary_path": reference["summary_path"],
                "transmission_proxy": reference["summary"]["transmission_proxy"],
                "reflection_proxy": reference["summary"]["reflection_proxy"],
                "max_intensity": reference["summary"]["max_intensity"],
            }
        )

    for design in designs:
        design_output_root = case_root_dir / design.design_id
        for wavelength in spec.wavelengths:
            reference = reference_cache[_wavelength_key(wavelength)]
            slab_result = _run_slab_case(
                base_case=base_case,
                design=design,
                wavelength=wavelength,
                epsilon_imag=spec.epsilon_imag,
                binary=binary,
                generated_configs_dir=generated_configs_dir,
                output_root=design_output_root,
                write_vtk=spec.write_vtk,
                repo_root=repo_root,
            )
            dataset_rows.append(
                _build_dataset_row(
                    design=design,
                    epsilon_imag=spec.epsilon_imag,
                    wavelength=wavelength,
                    slab_result=slab_result,
                    reference_result=reference,
                )
            )

    dataset_fieldnames = [
        "design_id",
        "split",
        "thickness",
        "epsilon_real",
        "epsilon_imag",
        "wavelength",
        "transmission_proxy",
        "reflection_proxy",
        "max_intensity",
        "reference_transmission_proxy",
        "reference_reflection_proxy",
        "reference_max_intensity",
        "normalized_transmission",
        "normalized_reflection",
        "benchmark_proxy_total",
        "benchmark_normalized_transmission",
        "benchmark_normalized_reflection",
        "normalized_peak_intensity",
        "slab_summary_path",
        "reference_summary_path",
    ]
    write_csv_rows(spec.output_directory / "dataset.csv", dataset_fieldnames, dataset_rows)
    write_csv_rows(
        spec.output_directory / "reference_cases.csv",
        ["wavelength", "summary_path", "transmission_proxy", "reflection_proxy", "max_intensity"],
        reference_rows,
    )

    split_counts = {
        split: sum(1 for design in designs if design.split == split) for split in ["train", "val", "test"]
    }
    sample_split_counts = {
        split: sum(1 for row in dataset_rows if row["split"] == split) for split in ["train", "val", "test"]
    }
    metadata = {
        "dataset_name": spec.dataset_name,
        "family": "dielectric_slab_family",
        "description": (
            "Parameterized dielectric slab family generated with the Neon scalar Helmholtz solver. "
            "Targets are normalized scalar summaries, not rigorous full-wave observables."
        ),
        "base_case_config": _relative_to_repo(spec.base_case_config, repo_root),
        "output_directory": _relative_to_repo(spec.output_directory, repo_root),
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "legacy_target_columns": list(LEGACY_SCALAR_TARGET_COLUMNS),
        "benchmark_target_columns": list(BENCHMARK_SCALAR_TARGET_COLUMNS),
        "available_target_sets": target_set_registry(),
        "parameter_domain": {
            "thickness": {"min": spec.thickness.min_value, "max": spec.thickness.max_value},
            "epsilon_real": {
                "min": spec.epsilon_real.min_value,
                "max": spec.epsilon_real.max_value,
            },
            "epsilon_imag": spec.epsilon_imag,
            "wavelength": {
                "min": min(spec.wavelengths),
                "max": max(spec.wavelengths),
                "values": spec.wavelengths,
            },
        },
        "num_designs": spec.num_designs,
        "num_samples": len(dataset_rows),
        "split_design_counts": split_counts,
        "split_sample_counts": sample_split_counts,
        "seed": spec.seed,
        "reference_definition": (
            "Each sample is normalized by a homogeneous reference case at the same wavelength."
        ),
        "benchmark_normalization": {
            "columns": {
                "transmission": "benchmark_normalized_transmission",
                "reflection": "benchmark_normalized_reflection",
            },
            "method": (
                "Closure-normalized partition of the slab run's coupled transmission and reflection "
                "monitor proxies. This is benchmark-facing only and is intended for the current "
                "lossless scalar normal-incidence slab family."
            ),
            "limitations": [
                "This is not a rigorous full-vector power normalization.",
                "This should not be treated as a general flux normalization for arbitrary geometries.",
                "This assumes the current slab benchmark remains lossless and normal-incidence.",
            ],
        },
        "limitations": [
            "Dataset generated with the Neon scalar Helmholtz solver only.",
            "Targets are monitor-based proxies and normalized intensity summaries.",
            "Benchmark-facing slab coefficients are closure-normalized scalar benchmark quantities only.",
            "The current surrogate domain is limited to the parameter ranges recorded here.",
        ],
    }
    write_json(spec.output_directory / "dataset_metadata.json", metadata)
    return metadata


def evaluate_single_slab_sample(
    *,
    dataset_metadata: dict[str, Any],
    repo_root: Path,
    build_dir: Path,
    output_directory: Path,
    thickness: float,
    epsilon_real: float,
    wavelength: float,
    epsilon_imag: float | None = None,
    design_id: str = "candidate",
    split: str = "candidate",
    write_vtk: bool = False,
) -> dict[str, Any]:
    base_case = load_json(resolve_repo_path(repo_root, dataset_metadata["base_case_config"]))
    _validate_base_case(base_case, resolve_repo_path(repo_root, dataset_metadata["base_case_config"]))

    generated_configs_dir = output_directory / "generated_configs"
    ensure_directory(generated_configs_dir)
    ensure_directory(output_directory / "reference")
    ensure_directory(output_directory / "candidate")

    binary = build_dir / "neon_run"
    reference = _run_reference_case(
        base_case=base_case,
        wavelength=wavelength,
        binary=binary,
        generated_configs_dir=generated_configs_dir,
        output_root=output_directory / "reference",
        write_vtk=write_vtk,
        repo_root=repo_root,
    )
    design = SlabDesign(
        design_id=design_id,
        split=split,
        thickness=thickness,
        epsilon_real=epsilon_real,
    )
    slab_result = _run_slab_case(
        base_case=base_case,
        design=design,
        wavelength=wavelength,
        epsilon_imag=epsilon_imag if epsilon_imag is not None else float(dataset_metadata["parameter_domain"]["epsilon_imag"]),
        binary=binary,
        generated_configs_dir=generated_configs_dir,
        output_root=output_directory / "candidate",
        write_vtk=write_vtk,
        repo_root=repo_root,
    )
    return _build_dataset_row(
        design=design,
        epsilon_imag=epsilon_imag if epsilon_imag is not None else float(dataset_metadata["parameter_domain"]["epsilon_imag"]),
        wavelength=wavelength,
        slab_result=slab_result,
        reference_result=reference,
    )


def _validate_base_case(base_case: dict[str, Any], base_case_path: Path) -> None:
    structures = base_case.get("structures", [])
    if len(structures) != 1:
        raise ValueError(f"{base_case_path} must contain exactly one slab structure for the slab-family workflow.")
    structure = structures[0]
    if structure.get("type") != "rectangle":
        raise ValueError(f"{base_case_path} must use a rectangle structure for the slab-family workflow.")


def _sample_designs(spec: SlabFamilySpec) -> list[SlabDesign]:
    rng = np.random.default_rng(spec.seed)
    thicknesses = rng.uniform(spec.thickness.min_value, spec.thickness.max_value, size=spec.num_designs)
    epsilon_values = rng.uniform(
        spec.epsilon_real.min_value,
        spec.epsilon_real.max_value,
        size=spec.num_designs,
    )

    split_sequence = _build_split_sequence(spec.num_designs, spec.split)
    permutation = rng.permutation(spec.num_designs)
    split_by_index = {int(index): split_sequence[position] for position, index in enumerate(permutation)}

    designs: list[SlabDesign] = []
    for index in range(spec.num_designs):
        designs.append(
            SlabDesign(
                design_id=f"design_{index:04d}",
                split=split_by_index[index],
                thickness=float(thicknesses[index]),
                epsilon_real=float(epsilon_values[index]),
            )
        )
    return designs


def _build_split_sequence(total: int, split: dict[str, float]) -> list[str]:
    ordered_keys = ["train", "val", "test"]
    ratios = [split.get(key, 0.0) for key in ordered_keys]
    raw_counts = [ratio * total for ratio in ratios]
    counts = [int(np.floor(value)) for value in raw_counts]
    remainder = total - sum(counts)

    fractional_order = sorted(
        range(len(ordered_keys)),
        key=lambda idx: raw_counts[idx] - counts[idx],
        reverse=True,
    )
    for idx in fractional_order[:remainder]:
        counts[idx] += 1

    sequence: list[str] = []
    for key, count in zip(ordered_keys, counts):
        sequence.extend([key] * count)
    return sequence


def _run_reference_case(
    *,
    base_case: dict[str, Any],
    wavelength: float,
    binary: Path,
    generated_configs_dir: Path,
    output_root: Path,
    write_vtk: bool,
    repo_root: Path,
) -> dict[str, Any]:
    output_directory = output_root / f"lambda_{format_float_tag(wavelength)}"
    config = _build_case_config(
        base_case=base_case,
        output_directory=output_directory,
        case_name=f"reference_lambda_{format_float_tag(wavelength)}",
        wavelength=wavelength,
        structure_update=None,
        write_vtk=write_vtk,
    )
    config_path = generated_configs_dir / f"reference_lambda_{format_float_tag(wavelength)}.json"
    write_json(config_path, config)
    run_neon(binary, config_path)
    summary_path = output_directory / "summary.csv"
    return {
        "summary": read_summary_csv(summary_path),
        "summary_path": _relative_to_repo(summary_path, repo_root),
    }


def _run_slab_case(
    *,
    base_case: dict[str, Any],
    design: SlabDesign,
    wavelength: float,
    epsilon_imag: float,
    binary: Path,
    generated_configs_dir: Path,
    output_root: Path,
    write_vtk: bool,
    repo_root: Path,
) -> dict[str, Any]:
    output_directory = output_root / f"lambda_{format_float_tag(wavelength)}"
    structure = dict(base_case["structures"][0])
    structure["size"] = [design.thickness, structure["size"][1]]
    structure["permittivity"] = {"real": design.epsilon_real, "imag": epsilon_imag}
    config = _build_case_config(
        base_case=base_case,
        output_directory=output_directory,
        case_name=f"{design.design_id}_lambda_{format_float_tag(wavelength)}",
        wavelength=wavelength,
        structure_update=structure,
        write_vtk=write_vtk,
    )
    config_path = generated_configs_dir / f"{design.design_id}_lambda_{format_float_tag(wavelength)}.json"
    write_json(config_path, config)
    run_neon(binary, config_path)
    summary_path = output_directory / "summary.csv"
    return {
        "summary": read_summary_csv(summary_path),
        "summary_path": _relative_to_repo(summary_path, repo_root),
    }


def _build_case_config(
    *,
    base_case: dict[str, Any],
    output_directory: Path,
    case_name: str,
    wavelength: float,
    structure_update: dict[str, Any] | None,
    write_vtk: bool,
) -> dict[str, Any]:
    config = copy.deepcopy(base_case)
    config["simulation"]["name"] = case_name
    config["simulation"]["output_directory"] = output_directory.as_posix()
    config["simulation"]["verbose"] = False
    config["simulation"]["write_vtk"] = write_vtk
    config["physics"]["wavelength"] = wavelength
    config["sweep"] = {"enabled": False, "wavelengths": []}
    if structure_update is None:
        config["structures"] = []
    else:
        config["structures"] = [structure_update]
    return config


def _build_dataset_row(
    *,
    design: SlabDesign,
    epsilon_imag: float,
    wavelength: float,
    slab_result: dict[str, Any],
    reference_result: dict[str, Any],
) -> dict[str, Any]:
    slab_summary = slab_result["summary"]
    reference_summary = reference_result["summary"]
    legacy_transmission = safe_ratio(
        slab_summary["transmission_proxy"],
        reference_summary["transmission_proxy"],
    )
    legacy_reflection = safe_ratio(
        slab_summary["reflection_proxy"],
        reference_summary["transmission_proxy"],
    )
    benchmark_metrics = benchmark_normalization_from_proxies(
        slab_summary["transmission_proxy"],
        slab_summary["reflection_proxy"],
    )
    return {
        "design_id": design.design_id,
        "split": design.split,
        "thickness": design.thickness,
        "epsilon_real": design.epsilon_real,
        "epsilon_imag": epsilon_imag,
        "wavelength": wavelength,
        "transmission_proxy": slab_summary["transmission_proxy"],
        "reflection_proxy": slab_summary["reflection_proxy"],
        "max_intensity": slab_summary["max_intensity"],
        "reference_transmission_proxy": reference_summary["transmission_proxy"],
        "reference_reflection_proxy": reference_summary["reflection_proxy"],
        "reference_max_intensity": reference_summary["max_intensity"],
        "normalized_transmission": legacy_transmission,
        "normalized_reflection": legacy_reflection,
        "benchmark_proxy_total": benchmark_metrics["benchmark_proxy_total"],
        "benchmark_normalized_transmission": benchmark_metrics["benchmark_normalized_transmission"],
        "benchmark_normalized_reflection": benchmark_metrics["benchmark_normalized_reflection"],
        "normalized_peak_intensity": safe_ratio(
            slab_summary["max_intensity"],
            reference_summary["max_intensity"],
        ),
        "slab_summary_path": slab_result["summary_path"],
        "reference_summary_path": reference_result["summary_path"],
    }


def _wavelength_key(wavelength: float) -> str:
    return format_float_tag(wavelength)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
