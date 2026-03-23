from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai.utils import load_json, read_csv_rows


@dataclass(frozen=True)
class StandardScaler:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StandardScaler":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
        )


@dataclass(frozen=True)
class SplitArray:
    features: np.ndarray
    targets: np.ndarray
    rows: list[dict[str, str]]


@dataclass(frozen=True)
class TabularDataset:
    dataset_directory: Path
    metadata: dict[str, Any]
    feature_columns: list[str]
    target_columns: list[str]
    splits: dict[str, SplitArray]

    @property
    def train(self) -> SplitArray:
        return self.splits["train"]

    @property
    def val(self) -> SplitArray:
        return self.splits["val"]

    @property
    def test(self) -> SplitArray:
        return self.splits["test"]


def load_tabular_dataset(
    dataset_directory: Path,
    *,
    feature_columns: list[str] | None = None,
    target_columns: list[str] | None = None,
) -> TabularDataset:
    dataset_directory = dataset_directory.resolve()
    metadata = load_json(dataset_directory / "dataset_metadata.json")
    feature_columns = feature_columns or list(metadata["feature_columns"])
    target_columns = target_columns or list(metadata["target_columns"])
    rows = read_csv_rows(dataset_directory / "dataset.csv")

    grouped_rows: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = row["split"]
        if split in grouped_rows:
            grouped_rows[split].append(row)

    splits: dict[str, SplitArray] = {}
    for split_name, split_rows in grouped_rows.items():
        splits[split_name] = SplitArray(
            features=_build_array(split_rows, feature_columns),
            targets=_build_array(split_rows, target_columns),
            rows=split_rows,
        )

    return TabularDataset(
        dataset_directory=dataset_directory,
        metadata=metadata,
        feature_columns=feature_columns,
        target_columns=target_columns,
        splits=splits,
    )


def apply_design_limits(dataset: TabularDataset, design_limits: dict[str, int]) -> TabularDataset:
    return apply_design_limits_with_seed(dataset, design_limits, selection_seed=None)


def apply_design_limits_with_seed(
    dataset: TabularDataset,
    design_limits: dict[str, int],
    *,
    selection_seed: int | None,
) -> TabularDataset:
    limited_splits: dict[str, SplitArray] = {}
    for split_name, split_data in dataset.splits.items():
        limit = int(design_limits.get(split_name, 0)) if design_limits.get(split_name) is not None else 0
        if limit <= 0:
            limited_rows = split_data.rows
        else:
            limited_rows = _limit_rows_by_design(split_data.rows, limit, selection_seed=selection_seed)
        limited_splits[split_name] = SplitArray(
            features=_build_array(limited_rows, dataset.feature_columns),
            targets=_build_array(limited_rows, dataset.target_columns),
            rows=limited_rows,
        )

    metadata = dict(dataset.metadata)
    metadata["design_limits"] = {key: int(value) for key, value in design_limits.items()}
    if selection_seed is not None:
        metadata["design_limit_selection_seed"] = int(selection_seed)
    return TabularDataset(
        dataset_directory=dataset.dataset_directory,
        metadata=metadata,
        feature_columns=dataset.feature_columns,
        target_columns=dataset.target_columns,
        splits=limited_splits,
    )


def fit_standard_scaler(values: np.ndarray) -> StandardScaler:
    if values.size == 0:
        raise ValueError("Cannot fit a scaler to an empty array.")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale < 1.0e-12, 1.0, scale)
    return StandardScaler(mean=mean, scale=scale)


def parameter_domain_bounds(metadata: dict[str, Any], feature_columns: list[str]) -> dict[str, list[float]]:
    minimums: list[float] = []
    maximums: list[float] = []
    for column in feature_columns:
        domain = metadata["parameter_domain"][column]
        minimums.append(float(domain["min"]))
        maximums.append(float(domain["max"]))
    return {"min": minimums, "max": maximums}


def _build_array(rows: list[dict[str, str]], columns: list[str]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(columns)), dtype=np.float64)
    return np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=np.float64,
    )


def _limit_rows_by_design(
    rows: list[dict[str, str]],
    limit: int,
    *,
    selection_seed: int | None,
) -> list[dict[str, str]]:
    unique_designs: list[str] = []
    seen_designs: set[str] = set()
    for row in rows:
        design_id = row["design_id"]
        if design_id not in seen_designs:
            unique_designs.append(design_id)
            seen_designs.add(design_id)
    if limit >= len(unique_designs):
        selected_design_set = set(unique_designs)
    elif selection_seed is None:
        selected_design_set = set(unique_designs[:limit])
    else:
        rng = np.random.default_rng(selection_seed)
        selected_design_set = set(
            rng.choice(np.asarray(unique_designs, dtype=object), size=limit, replace=False).tolist()
        )
    return [row for row in rows if row["design_id"] in selected_design_set]
