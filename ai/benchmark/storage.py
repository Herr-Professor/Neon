"""HDF5 storage for NeonBench v0.1.

Layout:
  /schema_version                    (attr: string)
  /generated_at                      (attr: string)
  /family                            (attr: string)
  /profile                           (attr: string)
  /provenance                        (attr: JSON string, stamped once)
  /split_manifest                    (attr: JSON string)
  /failed_cases                      (attr: JSON string)
  /samples/<sample_id>               group
      .physical_design_id, .simulation_id, .design_id, .split,
      .ood_category, .ood_source_family, .wavelength, .resolution,
      .field_mode, .design_params (JSON), .metrics (JSON), .targets (JSON),
      .config_hash, .quality
      field (dataset, complex, unique rows x nx)   [field_mode == "full"]
      centerline (dataset, nx x 2)                  [field_mode == "centerline"]
      x_coordinates, y_coordinates (datasets)

Only the parent process writes; workers run solvers in isolated directories.
Fields store the unique periodic rows 0..ny-2 only (row ny-1 duplicates row 0).
Resolution-OOD fields live in their own per-sample groups (variable shapes).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import h5py

from ai.benchmark.families import SCHEMA_VERSION


def unique_row_count(grid: dict[str, Any]) -> int:
    ny = int(grid["grid"]["ny"])
    return ny - 1 if grid["grid"].get("periodic_y") else ny


def store_sample(
    dataset_path: Path,
    *,
    family: str,
    sample_id: str,
    physical_design_id: str,
    simulation_id: str,
    design_id: str,
    split: str,
    ood_category: str,
    ood_source_family: str,
    wavelength: float,
    resolution: float,
    field_mode: str,
    design_params: dict[str, Any],
    metrics: dict[str, Any],
    targets: dict[str, Any],
    config_hash: str,
    quality: str,
    run_dir: Path,
    grid: dict[str, Any],
    profile: str,
) -> None:
    with h5py.File(dataset_path, "a") as handle:
        handle.attrs["schema_version"] = SCHEMA_VERSION
        handle.attrs["family"] = family
        handle.attrs["profile"] = profile
        group = handle.create_group(f"/samples/{sample_id}")
        group.attrs["physical_design_id"] = physical_design_id
        group.attrs["simulation_id"] = simulation_id
        group.attrs["design_id"] = design_id
        group.attrs["split"] = split
        group.attrs["ood_category"] = ood_category
        group.attrs["ood_source_family"] = ood_source_family
        group.attrs["wavelength"] = wavelength
        group.attrs["resolution"] = resolution
        group.attrs["field_mode"] = field_mode
        group.attrs["config_hash"] = config_hash
        group.attrs["quality"] = quality
        group.attrs["design_params"] = json.dumps(design_params, sort_keys=True)
        group.attrs["metrics"] = json.dumps(metrics, sort_keys=True)
        group.attrs["targets"] = json.dumps(targets, sort_keys=True)

        rows = unique_row_count(grid)
        if field_mode == "full":
            field_real = np.loadtxt(run_dir / "field_real.csv", delimiter=",", ndmin=2)
            field_imag = np.loadtxt(run_dir / "field_imag.csv", delimiter=",", ndmin=2)
            field = (field_real[:rows] + 1j * field_imag[:rows]).astype(np.complex128)
            group.create_dataset("field", data=field, compression="gzip")

        centerline = np.genfromtxt(
            run_dir / "centerline.csv", delimiter=",", names=True, dtype=float
        )
        names = centerline.dtype.names
        center = np.column_stack([centerline[name] for name in names])
        group.create_dataset("centerline", data=center, compression="gzip")
        group.attrs["centerline_columns"] = json.dumps(list(names))

        group.create_dataset(
            "x_coordinates",
            data=np.loadtxt(run_dir / "x_coordinates.csv", delimiter=",", skiprows=1, usecols=(1,)),
        )
        group.create_dataset(
            "y_coordinates",
            data=np.loadtxt(run_dir / "y_coordinates.csv", delimiter=",", skiprows=1, usecols=(1,)),
        )


def stamp_dataset(
    dataset_path: Path,
    *,
    family: str,
    profile: str,
    provenance: dict[str, Any],
    split_manifest: dict[str, Any],
    failed_cases: list[dict[str, Any]],
) -> None:
    with h5py.File(dataset_path, "a") as handle:
        handle.attrs["family"] = family
        handle.attrs["profile"] = profile
        handle.attrs["generated_at"] = datetime.now(timezone.utc).isoformat()
        handle.attrs["provenance"] = json.dumps(provenance, sort_keys=True)
        handle.attrs["split_manifest"] = json.dumps(split_manifest, sort_keys=True)
        handle.attrs["failed_cases"] = json.dumps(failed_cases, sort_keys=True)


def verify_dataset(
    dataset_path: Path,
    *,
    binary: Path,
    root: Path,
    expected_family: str,
) -> list[str]:
    """Full dataset verification: provenance, split manifest, sample integrity.
    Returns a list of violations (empty = verified)."""
    violations: list[str] = []
    import h5py as _h5py

    from ai.benchmark.provenance import verify_provenance
    from ai.benchmark.splits import verify_split_manifest

    with _h5py.File(dataset_path, "r") as handle:
        if handle.attrs.get("family") != expected_family:
            violations.append("family mismatch in dataset header")
        provenance = json.loads(handle.attrs.get("provenance", "{}"))
        violations.extend(verify_provenance(provenance, binary=binary, root=root))
        split_manifest = json.loads(handle.attrs.get("split_manifest", "{}"))
        violations.extend(verify_split_manifest(split_manifest))

        samples = handle["samples"]
        seen_samples: set[str] = set()
        for sample_id in samples:
            if sample_id in seen_samples:
                violations.append(f"duplicate sample group: {sample_id}")
            seen_samples.add(sample_id)
            group = samples[sample_id]
            if group.attrs.get("quality") != "passed":
                violations.append(f"quarantined sample stored: {sample_id}")
            for dataset in ("x_coordinates", "y_coordinates"):
                if dataset not in group:
                    violations.append(f"missing {dataset} in {sample_id}")
            if "centerline" not in group:
                violations.append(f"missing centerline in {sample_id}")
            if group.attrs.get("field_mode") == "full":
                if "field" not in group:
                    violations.append(f"missing field in full-mode sample {sample_id}")
                else:
                    field = group["field"]
                    if not np.all(np.isfinite(field[...])):
                        violations.append(f"non-finite field in {sample_id}")
    return violations
