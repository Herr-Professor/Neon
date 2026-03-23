from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai.operators.helmholtz_1d import discrete_centerline_residual_numpy, residual_statistics_numpy
from ai.utils import (
    ensure_directory,
    load_json,
    read_csv_rows,
    read_line_samples_csv,
    resolve_repo_path,
    write_csv_rows,
    write_json,
)


@dataclass(frozen=True)
class HybridDatasetPrepConfig:
    scalar_dataset_directory: Path
    output_directory: Path
    crop_x_min: float
    crop_x_max: float
    interface_exclusion_cells: int
    edge_exclusion_cells: int
    scalar_target_columns: list[str] | None
    overwrite_output: bool
    preview_design_ids: list[str]


@dataclass(frozen=True)
class HybridSplit:
    features: np.ndarray
    scalar_targets: np.ndarray
    field_targets: np.ndarray
    epsilon_profile: np.ndarray
    physics_mask: np.ndarray
    background_mask: np.ndarray
    source_side_mask: np.ndarray
    transmission_side_mask: np.ndarray
    reference_residual_mean: np.ndarray
    reference_residual_max: np.ndarray
    rows: list[dict[str, str]]


@dataclass(frozen=True)
class HybridCenterlineDataset:
    dataset_directory: Path
    metadata: dict[str, Any]
    feature_columns: list[str]
    scalar_target_columns: list[str]
    x_positions: np.ndarray
    dx: float
    splits: dict[str, HybridSplit]

    @property
    def train(self) -> HybridSplit:
        return self.splits["train"]

    @property
    def val(self) -> HybridSplit:
        return self.splits["val"]

    @property
    def test(self) -> HybridSplit:
        return self.splits["test"]


def load_hybrid_prep_config(config_path: Path, repo_root: Path) -> HybridDatasetPrepConfig:
    payload = load_json(config_path)
    return HybridDatasetPrepConfig(
        scalar_dataset_directory=resolve_repo_path(repo_root, payload["scalar_dataset_directory"]),
        output_directory=resolve_repo_path(repo_root, payload["output_directory"]),
        crop_x_min=float(payload["crop"]["x_min"]),
        crop_x_max=float(payload["crop"]["x_max"]),
        interface_exclusion_cells=int(payload.get("interface_exclusion_cells", 2)),
        edge_exclusion_cells=int(payload.get("edge_exclusion_cells", 1)),
        scalar_target_columns=(list(payload["scalar_target_columns"]) if payload.get("scalar_target_columns") else None),
        overwrite_output=bool(payload.get("overwrite_output", False)),
        preview_design_ids=list(payload.get("preview_design_ids", [])),
    )


def prepare_hybrid_centerline_dataset(
    config: HybridDatasetPrepConfig,
    repo_root: Path,
) -> dict[str, Any]:
    ensure_directory(config.output_directory, overwrite=config.overwrite_output)
    scalar_metadata = load_json(config.scalar_dataset_directory / "dataset_metadata.json")
    scalar_rows = read_csv_rows(config.scalar_dataset_directory / "dataset.csv")
    scalar_target_columns = list(config.scalar_target_columns or scalar_metadata["target_columns"])
    base_case = load_json(resolve_repo_path(repo_root, scalar_metadata["base_case_config"]))

    background_epsilon = _complex_value(base_case["physics"]["background_permittivity"])
    slab_center_x = float(base_case["structures"][0]["center"][0])

    first_centerline = read_line_samples_csv(
        resolve_repo_path(repo_root, scalar_rows[0]["slab_summary_path"]).parent / "centerline.csv"
    )
    crop_mask = (first_centerline["position"] >= config.crop_x_min) & (
        first_centerline["position"] <= config.crop_x_max
    )
    x_positions = first_centerline["position"][crop_mask]
    dx = float(np.mean(np.diff(x_positions)))

    features: list[list[float]] = []
    scalar_targets: list[list[float]] = []
    field_targets: list[np.ndarray] = []
    epsilon_profiles: list[np.ndarray] = []
    physics_masks: list[np.ndarray] = []
    background_masks: list[np.ndarray] = []
    source_side_masks: list[np.ndarray] = []
    transmission_side_masks: list[np.ndarray] = []
    sample_rows: list[dict[str, Any]] = []
    reference_residual_mean: list[float] = []
    reference_residual_max: list[float] = []

    for row in scalar_rows:
        summary_path = resolve_repo_path(repo_root, row["slab_summary_path"])
        centerline = read_line_samples_csv(summary_path.parent / "centerline.csv")
        local_positions = centerline["position"][crop_mask]
        if not np.allclose(local_positions, x_positions):
            raise ValueError("Centerline crop positions do not match across samples.")

        field = np.stack([centerline["real"][crop_mask], centerline["imag"][crop_mask]], axis=-1)
        epsilon_profile = _build_epsilon_profile(
            positions=x_positions,
            background_epsilon=background_epsilon,
            slab_center_x=slab_center_x,
            slab_thickness=float(row["thickness"]),
            slab_epsilon=np.asarray([float(row["epsilon_real"]), float(row["epsilon_imag"])], dtype=np.float64),
        )
        physics_mask = _build_physics_mask(
            positions=x_positions,
            epsilon_profile=epsilon_profile,
            edge_exclusion_cells=config.edge_exclusion_cells,
            interface_exclusion_cells=config.interface_exclusion_cells,
        )
        background_mask, source_side_mask, transmission_side_mask = _build_region_masks(
            positions=x_positions,
            epsilon_profile=epsilon_profile,
            background_epsilon=background_epsilon,
            slab_center_x=slab_center_x,
            slab_thickness=float(row["thickness"]),
        )
        residual = discrete_centerline_residual_numpy(
            field=field,
            epsilon_profile=epsilon_profile,
            wavelengths=float(row["wavelength"]),
            dx=dx,
        )
        residual_stats = residual_statistics_numpy(residual, physics_mask)

        features.append([float(row[column]) for column in scalar_metadata["feature_columns"]])
        scalar_targets.append([float(row[column]) for column in scalar_target_columns])
        field_targets.append(field)
        epsilon_profiles.append(epsilon_profile)
        physics_masks.append(physics_mask)
        background_masks.append(background_mask)
        source_side_masks.append(source_side_mask)
        transmission_side_masks.append(transmission_side_mask)
        reference_residual_mean.append(residual_stats["sample_mean"][0])
        reference_residual_max.append(residual_stats["sample_max"][0])

        sample_rows.append(
            {
                "design_id": row["design_id"],
                "split": row["split"],
                "wavelength": float(row["wavelength"]),
                "thickness": float(row["thickness"]),
                "epsilon_real": float(row["epsilon_real"]),
                "epsilon_imag": float(row["epsilon_imag"]),
                "scalar_summary_path": row["slab_summary_path"],
                "centerline_path": _relative_to_repo(summary_path.parent / "centerline.csv", repo_root),
                "reference_residual_mean": residual_stats["sample_mean"][0],
                "reference_residual_max": residual_stats["sample_max"][0],
            }
        )

    np.savez(
        config.output_directory / "hybrid_dataset.npz",
        features=np.asarray(features, dtype=np.float64),
        scalar_targets=np.asarray(scalar_targets, dtype=np.float64),
        field_targets=np.asarray(field_targets, dtype=np.float64),
        epsilon_profiles=np.asarray(epsilon_profiles, dtype=np.float64),
        physics_masks=np.asarray(physics_masks, dtype=bool),
        background_masks=np.asarray(background_masks, dtype=bool),
        source_side_masks=np.asarray(source_side_masks, dtype=bool),
        transmission_side_masks=np.asarray(transmission_side_masks, dtype=bool),
        x_positions=x_positions,
        reference_residual_mean=np.asarray(reference_residual_mean, dtype=np.float64),
        reference_residual_max=np.asarray(reference_residual_max, dtype=np.float64),
    )
    write_csv_rows(
        config.output_directory / "samples.csv",
        list(sample_rows[0].keys()),
        sample_rows,
    )

    metadata = {
        "family": "slab_centerline_hybrid",
        "description": (
            "Reduced centerline field dataset derived from the Neon scalar slab family. "
            "The associated physics loss uses a 1D centerline Helmholtz residual away from the source and crop edges."
        ),
        "scalar_dataset_directory": _relative_to_repo(config.scalar_dataset_directory, repo_root),
        "feature_columns": scalar_metadata["feature_columns"],
        "scalar_target_columns": scalar_target_columns,
        "parameter_domain": scalar_metadata["parameter_domain"],
        "field_target_columns": ["field_real", "field_imag"],
        "crop": {"x_min": config.crop_x_min, "x_max": config.crop_x_max},
        "dx": dx,
        "grid": {
            "nx": int(base_case["grid"]["nx"]),
            "ny": int(base_case["grid"]["ny"]),
            "dx": float(base_case["grid"]["dx"]),
            "dy": float(base_case["grid"]["dy"]),
        },
        "source": {
            "type": str(base_case["source"]["type"]),
            "x_index": int(base_case["source"]["x_index"]),
            "x_position": float(base_case["grid"]["dx"]) * int(base_case["source"]["x_index"]),
            "y_min_index": int(base_case["source"]["y_min_index"]),
            "y_max_index": int(base_case["source"]["y_max_index"]),
            "amplitude": float(base_case["source"]["amplitude"]),
            "phase_origin_x": float(base_case["source"].get("phase_origin_x", 0.0)),
            "phase_origin_y": float(base_case["source"].get("phase_origin_y", 0.0)),
            "incident_angle_deg": float(base_case["source"].get("incident_angle_deg", 0.0)),
        },
        "absorber": {
            "enabled": bool(base_case["physics"]["absorbing_layer"]["enabled"]),
            "mode": str(base_case["physics"]["absorbing_layer"]["mode"]),
            "pml_cells": int(base_case["physics"]["absorbing_layer"]["pml"]["cells"]),
            "sponge_cells": int(base_case["physics"]["absorbing_layer"]["sponge"]["cells"]),
        },
        "interface_exclusion_cells": int(config.interface_exclusion_cells),
        "edge_exclusion_cells": int(config.edge_exclusion_cells),
        "num_samples": len(sample_rows),
        "num_points_per_centerline": int(x_positions.shape[0]),
        "background_permittivity": {"real": float(background_epsilon[0]), "imag": float(background_epsilon[1])},
        "slab_center_x": slab_center_x,
        "linked_base_case_config": scalar_metadata["base_case_config"],
        "scalar_dataset_metadata_path": _relative_to_repo(
            config.scalar_dataset_directory / "dataset_metadata.json",
            repo_root,
        ),
        "limitations": [
            "The physics term is a reduced 1D centerline Helmholtz residual, not the full 2D residual.",
            "Residual points near crop edges and material interfaces are masked out.",
            "This dataset is specific to the slab family and normal-incidence centerline behavior.",
        ],
        "mean_reference_residual": float(np.mean(reference_residual_mean)),
        "max_reference_residual": float(np.max(reference_residual_max)),
    }
    write_json(config.output_directory / "dataset_metadata.json", metadata)

    if config.preview_design_ids:
        _write_preview_plots(
            output_directory=config.output_directory / "preview_plots",
            preview_design_ids=config.preview_design_ids,
            sample_rows=sample_rows,
            field_targets=np.asarray(field_targets, dtype=np.float64),
            x_positions=x_positions,
        )

    return metadata


def load_hybrid_dataset(dataset_directory: Path) -> HybridCenterlineDataset:
    dataset_directory = dataset_directory.resolve()
    metadata = load_json(dataset_directory / "dataset_metadata.json")
    metadata = _augment_metadata_from_linked_base_case(metadata)
    payload = np.load(dataset_directory / "hybrid_dataset.npz")
    rows = read_csv_rows(dataset_directory / "samples.csv")
    background_permittivity = _complex_value(metadata["background_permittivity"])

    background_masks = (
        np.asarray(payload["background_masks"], dtype=bool)
        if "background_masks" in payload
        else _compute_background_masks(np.asarray(payload["epsilon_profiles"], dtype=np.float64), background_permittivity)
    )
    source_side_masks = (
        np.asarray(payload["source_side_masks"], dtype=bool)
        if "source_side_masks" in payload
        else _compute_side_masks(
            positions=np.asarray(payload["x_positions"], dtype=np.float64),
            epsilon_profiles=np.asarray(payload["epsilon_profiles"], dtype=np.float64),
            background_epsilon=background_permittivity,
        )[0]
    )
    transmission_side_masks = (
        np.asarray(payload["transmission_side_masks"], dtype=bool)
        if "transmission_side_masks" in payload
        else _compute_side_masks(
            positions=np.asarray(payload["x_positions"], dtype=np.float64),
            epsilon_profiles=np.asarray(payload["epsilon_profiles"], dtype=np.float64),
            background_epsilon=background_permittivity,
        )[1]
    )

    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, row in enumerate(rows):
        if row["split"] in split_indices:
            split_indices[row["split"]].append(index)

    splits: dict[str, HybridSplit] = {}
    for split_name, indices in split_indices.items():
        splits[split_name] = HybridSplit(
            features=payload["features"][indices],
            scalar_targets=payload["scalar_targets"][indices],
            field_targets=payload["field_targets"][indices],
            epsilon_profile=payload["epsilon_profiles"][indices],
            physics_mask=payload["physics_masks"][indices],
            background_mask=background_masks[indices],
            source_side_mask=source_side_masks[indices],
            transmission_side_mask=transmission_side_masks[indices],
            reference_residual_mean=payload["reference_residual_mean"][indices],
            reference_residual_max=payload["reference_residual_max"][indices],
            rows=[rows[index] for index in indices],
        )

    return HybridCenterlineDataset(
        dataset_directory=dataset_directory,
        metadata=metadata,
        feature_columns=list(metadata["feature_columns"]),
        scalar_target_columns=list(metadata["scalar_target_columns"]),
        x_positions=np.asarray(payload["x_positions"], dtype=np.float64),
        dx=float(metadata["dx"]),
        splits=splits,
    )


def apply_design_limits(dataset: HybridCenterlineDataset, design_limits: dict[str, int]) -> HybridCenterlineDataset:
    return apply_design_limits_with_seed(dataset, design_limits, selection_seed=None)


def apply_design_limits_with_seed(
    dataset: HybridCenterlineDataset,
    design_limits: dict[str, int],
    *,
    selection_seed: int | None,
) -> HybridCenterlineDataset:
    limited_splits: dict[str, HybridSplit] = {}
    for split_name, split in dataset.splits.items():
        limit = int(design_limits.get(split_name, 0)) if design_limits.get(split_name) is not None else 0
        if limit <= 0:
            indices = list(range(len(split.rows)))
        else:
            indices = _limited_indices(split.rows, limit, selection_seed=selection_seed)
        limited_splits[split_name] = HybridSplit(
            features=split.features[indices],
            scalar_targets=split.scalar_targets[indices],
            field_targets=split.field_targets[indices],
            epsilon_profile=split.epsilon_profile[indices],
            physics_mask=split.physics_mask[indices],
            background_mask=split.background_mask[indices],
            source_side_mask=split.source_side_mask[indices],
            transmission_side_mask=split.transmission_side_mask[indices],
            reference_residual_mean=split.reference_residual_mean[indices],
            reference_residual_max=split.reference_residual_max[indices],
            rows=[split.rows[index] for index in indices],
        )

    metadata = dict(dataset.metadata)
    metadata["design_limits"] = {key: int(value) for key, value in design_limits.items()}
    if selection_seed is not None:
        metadata["design_limit_selection_seed"] = int(selection_seed)
    return HybridCenterlineDataset(
        dataset_directory=dataset.dataset_directory,
        metadata=metadata,
        feature_columns=dataset.feature_columns,
        scalar_target_columns=dataset.scalar_target_columns,
        x_positions=dataset.x_positions,
        dx=dataset.dx,
        splits=limited_splits,
    )


def _build_epsilon_profile(
    *,
    positions: np.ndarray,
    background_epsilon: np.ndarray,
    slab_center_x: float,
    slab_thickness: float,
    slab_epsilon: np.ndarray,
) -> np.ndarray:
    profile = np.tile(background_epsilon.reshape(1, 2), (positions.shape[0], 1))
    left_edge = slab_center_x - 0.5 * slab_thickness
    right_edge = slab_center_x + 0.5 * slab_thickness
    inside = (positions >= left_edge) & (positions <= right_edge)
    profile[inside] = slab_epsilon
    return profile


def _build_physics_mask(
    *,
    positions: np.ndarray,
    epsilon_profile: np.ndarray,
    edge_exclusion_cells: int,
    interface_exclusion_cells: int,
) -> np.ndarray:
    mask = np.ones(positions.shape[0], dtype=bool)
    if edge_exclusion_cells > 0:
        mask[:edge_exclusion_cells] = False
        mask[-edge_exclusion_cells:] = False

    epsilon_changes = np.any(np.abs(np.diff(epsilon_profile, axis=0)) > 1.0e-12, axis=1)
    interface_indices = np.flatnonzero(epsilon_changes)
    for interface_index in interface_indices:
        start = max(interface_index - interface_exclusion_cells, 0)
        end = min(interface_index + interface_exclusion_cells + 2, positions.shape[0])
        mask[start:end] = False
    return mask


def _build_region_masks(
    *,
    positions: np.ndarray,
    epsilon_profile: np.ndarray,
    background_epsilon: np.ndarray,
    slab_center_x: float,
    slab_thickness: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    background_mask = np.all(np.abs(epsilon_profile - background_epsilon.reshape(1, 2)) <= 1.0e-12, axis=-1)
    left_edge = slab_center_x - 0.5 * slab_thickness
    right_edge = slab_center_x + 0.5 * slab_thickness
    source_side_mask = background_mask & (positions < left_edge)
    transmission_side_mask = background_mask & (positions > right_edge)
    return background_mask, source_side_mask, transmission_side_mask


def _compute_background_masks(epsilon_profiles: np.ndarray, background_epsilon: np.ndarray) -> np.ndarray:
    return np.all(np.abs(epsilon_profiles - background_epsilon.reshape(1, 1, 2)) <= 1.0e-12, axis=-1)


def _compute_side_masks(
    *,
    positions: np.ndarray,
    epsilon_profiles: np.ndarray,
    background_epsilon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    background_masks = _compute_background_masks(epsilon_profiles, background_epsilon)
    source_side_masks = np.zeros_like(background_masks, dtype=bool)
    transmission_side_masks = np.zeros_like(background_masks, dtype=bool)
    for sample_index in range(epsilon_profiles.shape[0]):
        non_background = ~background_masks[sample_index]
        if not np.any(non_background):
            continue
        first_material = int(np.flatnonzero(non_background)[0])
        last_material = int(np.flatnonzero(non_background)[-1])
        source_side_masks[sample_index, :first_material] = background_masks[sample_index, :first_material]
        transmission_side_masks[sample_index, last_material + 1 :] = background_masks[sample_index, last_material + 1 :]
    return source_side_masks, transmission_side_masks


def source_x_position(metadata: dict[str, Any], source_region_index: int | None = None) -> float:
    if source_region_index is not None:
        if "grid" not in metadata:
            raise ValueError("Dataset metadata does not include grid information needed for source_region_index.")
        return float(metadata["grid"]["dx"]) * int(source_region_index)
    if "source" in metadata and "x_position" in metadata["source"]:
        return float(metadata["source"]["x_position"])
    if "source" in metadata and "x_index" in metadata["source"] and "grid" in metadata:
        return float(metadata["grid"]["dx"]) * int(metadata["source"]["x_index"])
    raise ValueError("Dataset metadata does not include enough source information to derive a source x-position.")


def build_source_region_mask(
    *,
    split: HybridSplit,
    positions: np.ndarray,
    source_x_position_value: float,
    boundary_region_width: int,
) -> np.ndarray:
    mask = np.array(split.source_side_mask, copy=True, dtype=bool)
    if boundary_region_width > 0:
        mask[:, :boundary_region_width] = False
    mask &= positions.reshape(1, -1) >= source_x_position_value
    return mask


def build_boundary_region_mask(
    *,
    split: HybridSplit,
    boundary_region_width: int,
) -> np.ndarray:
    mask = np.zeros_like(split.transmission_side_mask, dtype=bool)
    if boundary_region_width <= 0:
        return mask
    mask[:, -boundary_region_width:] = True
    mask &= split.transmission_side_mask
    return mask


def _augment_metadata_from_linked_base_case(metadata: dict[str, Any]) -> dict[str, Any]:
    if "grid" in metadata and "source" in metadata and "absorber" in metadata:
        return metadata

    linked_path_value = metadata.get("linked_base_case_config")
    if not linked_path_value:
        return metadata

    repo_root = Path(__file__).resolve().parents[2]
    linked_path = resolve_repo_path(repo_root, str(linked_path_value))
    if not linked_path.exists():
        return metadata

    base_case = load_json(linked_path)
    updated = dict(metadata)
    if "grid" not in updated:
        updated["grid"] = {
            "nx": int(base_case["grid"]["nx"]),
            "ny": int(base_case["grid"]["ny"]),
            "dx": float(base_case["grid"]["dx"]),
            "dy": float(base_case["grid"]["dy"]),
        }
    if "source" not in updated:
        updated["source"] = {
            "type": str(base_case["source"]["type"]),
            "x_index": int(base_case["source"]["x_index"]),
            "x_position": float(base_case["grid"]["dx"]) * int(base_case["source"]["x_index"]),
            "y_min_index": int(base_case["source"]["y_min_index"]),
            "y_max_index": int(base_case["source"]["y_max_index"]),
            "amplitude": float(base_case["source"]["amplitude"]),
            "phase_origin_x": float(base_case["source"].get("phase_origin_x", 0.0)),
            "phase_origin_y": float(base_case["source"].get("phase_origin_y", 0.0)),
            "incident_angle_deg": float(base_case["source"].get("incident_angle_deg", 0.0)),
        }
    if "absorber" not in updated:
        updated["absorber"] = {
            "enabled": bool(base_case["physics"]["absorbing_layer"]["enabled"]),
            "mode": str(base_case["physics"]["absorbing_layer"]["mode"]),
            "pml_cells": int(base_case["physics"]["absorbing_layer"]["pml"]["cells"]),
            "sponge_cells": int(base_case["physics"]["absorbing_layer"]["sponge"]["cells"]),
        }
    return updated


def _complex_value(payload: Any) -> np.ndarray:
    if isinstance(payload, dict):
        return np.asarray([float(payload.get("real", 0.0)), float(payload.get("imag", 0.0))], dtype=np.float64)
    return np.asarray([float(payload), 0.0], dtype=np.float64)


def _limited_indices(rows: list[dict[str, str]], limit: int, *, selection_seed: int | None) -> list[int]:
    unique_designs: list[str] = []
    seen_designs: set[str] = set()
    for index, row in enumerate(rows):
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

    indices: list[int] = []
    for index, row in enumerate(rows):
        if row["design_id"] in selected_design_set:
            indices.append(index)
    return indices


def _write_preview_plots(
    *,
    output_directory: Path,
    preview_design_ids: list[str],
    sample_rows: list[dict[str, Any]],
    field_targets: np.ndarray,
    x_positions: np.ndarray,
) -> None:
    ensure_directory(output_directory)
    preview_set = set(preview_design_ids)
    for index, row in enumerate(sample_rows):
        if row["design_id"] not in preview_set:
            continue
        field = field_targets[index]
        intensity = np.sum(field**2, axis=-1)
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.5), sharex=True)
        axes[0].plot(x_positions, field[:, 0])
        axes[0].set_ylabel("Real")
        axes[1].plot(x_positions, field[:, 1])
        axes[1].set_ylabel("Imag")
        axes[2].plot(x_positions, intensity)
        axes[2].set_ylabel("Intensity")
        axes[2].set_xlabel("x")
        fig.suptitle(f"Reference Centerline: {row['design_id']} / lambda={row['wavelength']}")
        fig.tight_layout()
        fig.savefig(output_directory / f"{row['design_id']}_lambda_{row['wavelength']}.png", dpi=160)
        plt.close(fig)


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
