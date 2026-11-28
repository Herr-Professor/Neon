"""Load NeonBench v0.1 HDF5 datasets as tabular train/val/test/OOD splits.

The result is a ``TabularDataset`` (same type the legacy CSV loader returns), so
every existing trainer and evaluator can consume NeonBench data unchanged.

Splits:
  train / val / test       in-distribution, split by design identity (60/20/20)
  ood_<category>           one split per OOD category present in the file

Rows carry ``design_id``, ``sample_id``, ``split`` and ``ood_category`` so
design-level subsetting (``apply_design_limits_with_seed``) and per-design
aggregation keep working.

OOD samples whose design parameters do not cover the requested feature columns
(``geometry_shift`` samples come from another family's parameter space) cannot
be featurized; they are skipped and counted in ``metadata["skipped_samples"]``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ai.datasets.tabular import SplitArray, TabularDataset

ID_SPLITS = ("train", "val", "test")

# Default scalar targets per family (protocol section 2; F4 = resonance location).
DEFAULT_TARGETS: dict[str, list[str]] = {
    "F1": ["k_eff", "phase_error"],
    "F2": ["T", "R"],
    "F3": ["T", "R"],
    # Solver-measured peak (parabolic refinement over the 5-probe scan) and peak
    # transmission. lambda_resonance is the analytic discrete Fabry-Perot value
    # computed from the covered cells, i.e. a formula of the inputs rather than a
    # solver output, so it is a reference, not a learning target.
    "F4": ["lambda_peak", "T_max"],
    "F5": ["T", "R"],
    "F6": ["T", "R", "absorption_1tr"],
}

# Families whose default targets are per design rather than per (design, wavelength):
# their rows are deduplicated to one per design and wavelength is not a feature.
PER_DESIGN_FAMILIES = frozenset({"F4"})


def default_feature_columns(family: str) -> list[str]:
    from ai.benchmark.families import families

    params = list(families()[family].design_params)
    return params if family in PER_DESIGN_FAMILIES else [*params, "wavelength"]


def load_neonbench_dataset(
    dataset_path: Path,
    *,
    feature_columns: list[str] | None = None,
    target_columns: list[str] | None = None,
    include_ood: bool = True,
) -> TabularDataset:
    import h5py

    dataset_path = Path(dataset_path).resolve()
    with h5py.File(dataset_path, "r") as handle:
        family = str(handle.attrs["family"])
        profile = str(handle.attrs.get("profile", ""))
        provenance = json.loads(handle.attrs.get("provenance", "{}"))
        samples = handle["samples"]
        raw_rows = [_sample_row(sample_id, samples[sample_id]) for sample_id in sorted(samples)]

    feature_columns = list(feature_columns or default_feature_columns(family))
    target_columns = list(target_columns or DEFAULT_TARGETS[family])
    per_design = family in PER_DESIGN_FAMILIES and "wavelength" not in feature_columns

    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in ID_SPLITS}
    skipped: dict[str, int] = {}
    seen_designs: set[tuple[str, str]] = set()
    for row in raw_rows:
        split = row["split"] if row["ood_category"] == "id" else f"ood_{row['ood_category']}"
        if split.startswith("ood_") and not include_ood:
            continue
        if split not in ID_SPLITS and not split.startswith("ood_"):
            continue
        if not all(_finite(row.get(column)) for column in (*feature_columns, *target_columns)):
            skipped[split] = skipped.get(split, 0) + 1
            continue
        if per_design:
            key = (split, row["design_id"])
            if key in seen_designs:
                continue
            seen_designs.add(key)
        grouped.setdefault(split, []).append(row)

    splits = {
        name: SplitArray(
            features=_array(rows, feature_columns),
            targets=_array(rows, target_columns),
            rows=rows,
        )
        for name, rows in grouped.items()
    }
    metadata = {
        "source": "neonbench",
        "dataset_path": dataset_path.as_posix(),
        "family": family,
        "profile": profile,
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "parameter_domain": _parameter_domain(family, feature_columns, grouped),
        "split_sizes": {name: len(rows) for name, rows in grouped.items()},
        "design_counts": {
            name: len({row["design_id"] for row in rows}) for name, rows in grouped.items()
        },
        "skipped_samples": skipped,
        "solver_binary_sha256": provenance.get("solver_binary_sha256"),
    }
    return TabularDataset(
        dataset_directory=dataset_path.parent,
        metadata=metadata,
        feature_columns=feature_columns,
        target_columns=target_columns,
        splits=splits,
    )


def ood_split_names(dataset: TabularDataset) -> list[str]:
    return sorted(name for name in dataset.splits if name.startswith("ood_"))


def _sample_row(sample_id: str, group: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "design_id": str(group.attrs["design_id"]),
        "split": str(group.attrs["split"]),
        "ood_category": str(group.attrs.get("ood_category", "id")) or "id",
        "wavelength": float(group.attrs["wavelength"]),
        "resolution": float(group.attrs["resolution"]),
    }
    row.update(json.loads(group.attrs.get("design_params", "{}")))
    for name, value in json.loads(group.attrs.get("targets", "{}")).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            row[name] = float(value)
    return row


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _array(rows: list[dict[str, Any]], columns: list[str]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(columns)), dtype=np.float64)
    return np.asarray([[float(row[column]) for column in columns] for row in rows], dtype=np.float64)


def _parameter_domain(
    family: str,
    feature_columns: list[str],
    grouped: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    """Training domain per feature: the family's declared parameter range, else
    the observed ID range (e.g. wavelength)."""
    from ai.benchmark.families import families

    declared = families()[family].design_params
    id_rows = [row for name in ID_SPLITS for row in grouped.get(name, [])]
    domain: dict[str, dict[str, float]] = {}
    for column in feature_columns:
        if column in declared:
            domain[column] = {
                "min": float(declared[column].min_value),
                "max": float(declared[column].max_value),
            }
        else:
            values = [float(row[column]) for row in id_rows]
            domain[column] = {
                "min": float(min(values)) if values else float("nan"),
                "max": float(max(values)) if values else float("nan"),
            }
    return domain
