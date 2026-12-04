"""NeonBench v0.1 family registry.

Each family is defined by a validated base config (``examples/configs/neonbench/``)
plus a parameter domain, wavelength policy, structure-building rule, and storage
policy. The generator and the qualification harness consume this registry only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG_DIR = REPO_ROOT / "examples" / "configs" / "neonbench"

SCHEMA_VERSION = "neonbench-0.2"
GENERATOR_VERSION = "0.2.0"

# ID wavelength grids (in-domain) per family.
WAVELENGTH_GRIDS = {
    "F1": np.linspace(0.7, 1.3, 7).tolist(),
    "F2": np.linspace(0.7, 1.3, 7).tolist(),
    "F3": np.linspace(0.7, 1.3, 7).tolist(),
    "F5": np.linspace(0.7, 1.3, 7).tolist(),
    "F6": np.linspace(0.7, 1.3, 7).tolist(),
}

# Family key -> F4 special: resonance probes around lambda_res = 2 L sqrt(eps) / m.
F4_RESONANCE_PROBES = (0.95, 0.98, 1.00, 1.02, 1.05)
F4_M_OPTIONS = (1, 2)

# Profile design counts (designs, wavelengths per design).
PROFILES = {
    "smoke": {"designs": 2, "wavelengths": 2},
    "dev": {"designs": 16, "wavelengths": 6},
    "final": {"designs": 400, "wavelengths": 6},
}

# OOD category design counts per profile (designs per category; resolution shift
# re-solves a subset of ID designs, so its count is relative to ID designs).
OOD_PROFILES = {
    "smoke": {"near_parameter": 2, "far_parameter": 1, "material_shift": 1,
              "wavelength_shift": 1, "resolution_shift": 1, "geometry_shift": 1},
    "dev": {"near_parameter": 12, "far_parameter": 8, "material_shift": 8,
            "wavelength_shift": 8, "resolution_shift": 8, "geometry_shift": 8},
    "final": {"near_parameter": 60, "far_parameter": 40, "material_shift": 40,
              "wavelength_shift": 40, "resolution_shift": 40, "geometry_shift": 40},
}

# ID split ratios (by design identity).
ID_SPLIT = {"train": 0.6, "val": 0.2, "test": 0.2}

# Quality thresholds per family. These are run-integrity gates (a sample beyond
# them indicates a broken run), not the paper-grade bar: the qualification
# harness (ai/benchmark/qualification.py) carries the protocol thresholds, and
# the observed closure distribution is recorded with the dataset for the
# compliance table.
QUALITY = {
    "F1": {"closure_max": None, "absorption_min": None},
    "F2": {"closure_max": 0.05, "absorption_min": None},
    "F3": {"closure_max": 0.05, "absorption_min": None},
    "F4": {"closure_max": 0.05, "absorption_min": None},
    "F5": {"closure_max": 0.05, "absorption_min": None},
    "F6": {"closure_max": 0.05, "absorption_min": 1.0e-4},
}


@dataclass(frozen=True)
class ParameterRange:
    min_value: float
    max_value: float

    def contains(self, value: float) -> bool:
        return self.min_value <= value <= self.max_value


@dataclass(frozen=True)
class FamilySpec:
    key: str
    name: str
    base_config_path: Path
    design_params: dict[str, ParameterRange]
    wavelengths: list[float]
    field_mode: str  # "centerline" | "full"
    reference_observables: bool
    lossless: bool
    pml_half_lambda: bool  # F4: scale PML cells with 0.5 * lambda / dx
    subwavelength_ring: bool
    monitors_enabled: bool
    build_structures: Callable[[dict[str, float]], list[dict[str, Any]]]
    headline_observable: str


def _slab_structures(params: dict[str, float]) -> list[dict[str, Any]]:
    return [{
        "type": "rectangle",
        "name": "slab",
        "center": [1.0, 0.5],
        "size": [params["thickness"], 1.0],
        "permittivity": params["epsilon_real"],
    }]


def _multilayer_structures(params: dict[str, float]) -> list[dict[str, Any]]:
    return [
        {"type": "rectangle", "name": "stack_hl", "center": [1.75, 0.5],
         "size": [params["thickness_hl"], 1.0], "permittivity": params["epsilon_hl"]},
        {"type": "rectangle", "name": "stack_l", "center": [2.0, 0.5],
         "size": [params["thickness_l"], 1.0], "permittivity": params["epsilon_l"]},
        {"type": "rectangle", "name": "stack_hr", "center": [2.25, 0.5],
         "size": [params["thickness_hl"], 1.0], "permittivity": params["epsilon_hl"]},
    ]


def _cavity_structures(params: dict[str, float]) -> list[dict[str, Any]]:
    return [{
        "type": "rectangle",
        "name": "cavity",
        "center": [6.0, 0.5],
        "size": [params["thickness"], 1.0],
        "permittivity": params["epsilon_real"],
    }]


def _circle_structures(lossy: bool) -> Callable[[dict[str, float]], list[dict[str, Any]]]:
    def build(params: dict[str, float]) -> list[dict[str, Any]]:
        permittivity: Any = params["epsilon_real"]
        if lossy:
            permittivity = {"real": params["epsilon_real"], "imag": params["epsilon_imag"]}
        return [{
            "type": "circle",
            "name": "cylinder",
            "center": [1.0, 0.2],
            "size": [0.0, 0.0],
            "radius": params["radius"],
            "permittivity": permittivity,
        }]
    return build


def families() -> dict[str, FamilySpec]:
    return {
        "F1": FamilySpec(
            key="F1", name="homogeneous",
            base_config_path=BASE_CONFIG_DIR / "base_f1_homogeneous.json",
            design_params={"epsilon_real": ParameterRange(1.0, 2.5)},
            wavelengths=WAVELENGTH_GRIDS["F1"],
            field_mode="centerline", reference_observables=False, lossless=True,
            pml_half_lambda=False, subwavelength_ring=False, monitors_enabled=True,
            build_structures=lambda params: [],
            headline_observable="phase_advance",
        ),
        "F2": FamilySpec(
            key="F2", name="single_slab",
            base_config_path=BASE_CONFIG_DIR / "base_f2_single_slab.json",
            design_params={
                "thickness": ParameterRange(0.10, 0.50),
                "epsilon_real": ParameterRange(1.5, 4.0),
            },
            wavelengths=WAVELENGTH_GRIDS["F2"],
            field_mode="centerline", reference_observables=True, lossless=True,
            pml_half_lambda=False, subwavelength_ring=False, monitors_enabled=True,
            build_structures=_slab_structures,
            headline_observable="transmission",
        ),
        "F3": FamilySpec(
            key="F3", name="multilayer",
            base_config_path=BASE_CONFIG_DIR / "base_f3_multilayer.json",
            design_params={
                "thickness_hl": ParameterRange(0.15, 0.35),
                "epsilon_hl": ParameterRange(3.0, 5.0),
                "thickness_l": ParameterRange(0.15, 0.35),
                "epsilon_l": ParameterRange(1.0, 2.0),
            },
            wavelengths=WAVELENGTH_GRIDS["F3"],
            field_mode="centerline", reference_observables=True, lossless=True,
            pml_half_lambda=False, subwavelength_ring=False, monitors_enabled=True,
            build_structures=_multilayer_structures,
            headline_observable="transmission",
        ),
        "F4": FamilySpec(
            key="F4", name="resonant_cavity",
            base_config_path=BASE_CONFIG_DIR / "base_f4_resonant_cavity.json",
            design_params={
                "thickness": ParameterRange(0.6, 1.0),
                "epsilon_real": ParameterRange(4.0, 8.0),
                "m": ParameterRange(1.0, 2.0),
            },
            wavelengths=[],  # probe set built per design around lambda_res
            field_mode="centerline", reference_observables=True, lossless=True,
            pml_half_lambda=True, subwavelength_ring=False, monitors_enabled=True,
            build_structures=_cavity_structures,
            headline_observable="resonance_location",
        ),
        "F5": FamilySpec(
            key="F5", name="circular_inclusion",
            base_config_path=BASE_CONFIG_DIR / "base_f5_circular_inclusion.json",
            design_params={
                "radius": ParameterRange(0.02, 0.08),
                "epsilon_real": ParameterRange(1.5, 3.0),
            },
            wavelengths=WAVELENGTH_GRIDS["F5"],
            field_mode="full", reference_observables=True, lossless=True,
            pml_half_lambda=False, subwavelength_ring=True, monitors_enabled=True,
            build_structures=_circle_structures(lossy=False),
            headline_observable="exterior_field",
        ),
        "F6": FamilySpec(
            key="F6", name="lossy_inclusion",
            base_config_path=BASE_CONFIG_DIR / "base_f6_lossy_inclusion.json",
            design_params={
                "radius": ParameterRange(0.02, 0.08),
                "epsilon_real": ParameterRange(1.5, 3.0),
                "epsilon_imag": ParameterRange(0.05, 0.4),
            },
            wavelengths=WAVELENGTH_GRIDS["F6"],
            field_mode="full", reference_observables=True, lossless=False,
            pml_half_lambda=False, subwavelength_ring=True, monitors_enabled=True,
            build_structures=_circle_structures(lossy=True),
            headline_observable="volumetric_absorption",
        ),
    }


def resonance_wavelength(params: dict[str, float]) -> float:
    """Fabry-Perot estimate 2 L sqrt(eps) / m (protocol section 1.5)."""
    return 2.0 * params["thickness"] * np.sqrt(params["epsilon_real"]) / float(params["m"])


def family_wavelengths(spec: FamilySpec, params: dict[str, float]) -> list[float]:
    """Per-design wavelength set: F4 probes around the resonance, others sample
    the ID grid without replacement."""
    if spec.key == "F4":
        lam_res = resonance_wavelength(params)
        return [round(lam_res * probe, 6) for probe in F4_RESONANCE_PROBES]
    return list(spec.wavelengths)


def refine_grid(config: dict[str, Any], scale: int) -> None:
    """Refine a sample config in place by an integer factor, same physical layout.

    Row ranges that cover the full periodic ring (0..ny-2) must still cover it:
    ny-2 does NOT scale linearly. Multiplying it left ring rows unsourced on every
    refined run (2026-11-30 fix), so the incident wave was not y-uniform."""
    if scale == 1:
        return
    grid = config["grid"]
    old_last = grid["ny"] - 2
    for key, count in (("dx", "nx"), ("dy", "ny")):
        grid[key] /= scale
        grid[count] = (grid[count] - 1) * scale + 1
    for section, columns in (("source", ("x_index",)), ("monitors", ("left_x_index", "right_x_index"))):
        block = config[section]
        for key in columns:
            block[key] *= scale
        full_ring = block["y_min_index"] == 0 and block["y_max_index"] == old_last
        block["y_min_index"] *= scale
        block["y_max_index"] = grid["ny"] - 2 if full_ring else block["y_max_index"] * scale
    config["physics"]["absorbing_layer"]["pml"]["cells"] *= scale


def build_sample_config(
    spec: FamilySpec,
    base_config: dict[str, Any],
    params: dict[str, float],
    wavelength: float,
    output_directory: str,
    case_name: str,
    *,
    pml_scale_cells: int | None = None,
    absorption_budget: float = 6.0,
    structures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the per-sample run config from the family base config."""
    config = copy.deepcopy(base_config)
    config["simulation"]["name"] = case_name
    config["simulation"]["output_directory"] = output_directory
    config["simulation"]["verbose"] = False
    config["simulation"]["write_vtk"] = False
    config["geometry"] = {"averaging": "arithmetic"}
    config["physics"]["wavelength"] = wavelength
    if spec.reference_observables:
        config["observables"]["reference"] = {
            "enabled": True,
            "homogeneous_reference": True,
            # F6 needs the reference field to evaluate the normalized
            # volumetric absorption denominator |A+_ref|^2.
            "write_reference_field": spec.key == "F6",
        }
    else:
        config["observables"]["reference"] = {
            "enabled": False,
            "homogeneous_reference": True,
            "write_reference_field": False,
        }
    config["sweep"] = {"enabled": False, "wavelengths": []}
    # Absorption budget: the scalar PML profile is quadratic, so the complex
    # phase accumulated through the PML is k0 * max_stretch * (cells*dx) / 3.
    # A budget of 6 rad gives a theoretical reflection ~e^-12 ~ 6e-6; with the
    # base max_stretch=3 the budget is only met near the shortest wavelengths,
    # so it is scaled up per run (the base configs keep the audit-era default).
    pml = config["physics"]["absorbing_layer"]["pml"]
    k0 = 2.0 * np.pi / wavelength
    stretch_min = 3.0 * absorption_budget / (k0 * pml["cells"] * config["grid"]["dx"])
    pml["max_stretch"] = max(float(pml["max_stretch"]), stretch_min)
    if spec.pml_half_lambda:
        dx = config["grid"]["dx"]
        cells = int(np.ceil(0.5 * wavelength / dx))
        config["physics"]["absorbing_layer"]["pml"]["cells"] = cells
        config["source"]["x_index"] = int(np.ceil((0.5 * wavelength + 0.25) / dx))
        config["monitors"]["left_x_index"] = int(np.ceil((0.5 * wavelength + 0.75) / dx))
        domain_x = (config["grid"]["nx"] - 1) * dx
        config["monitors"]["right_x_index"] = int(
            np.floor((domain_x - 0.5 * wavelength - 0.5) / dx)
        )
    elif pml_scale_cells is not None:
        config["physics"]["absorbing_layer"]["pml"]["cells"] = pml_scale_cells
    structures = structures if structures is not None else spec.build_structures(params)
    config["structures"] = structures
    # Applies to every F2 sample with a slab, whether the structures were passed
    # in (qualification) or derived from params (dataset generator). Previously
    # it keyed on the *argument*, so generated samples kept the base layout and
    # thick slabs (> 0.4) covered the left monitor (2026-11-15 fix).
    if spec.key == "F2" and structures:
        # Probes must stay outside the structure for every design in the range:
        # with thickness up to 0.5 the slab faces reach x = 0.75 / 1.25, which
        # the base-config monitors (0.8 / 1.4) would sit inside of. Lay out the
        # source, the left monitor and the domain extent per sample instead
        # (structure-free probes, e.g. the PML row, keep the base layout).
        dx = config["grid"]["dx"]
        slabs = structures
        thickness = slabs[0]["size"][0]
        left_face = 1.0 - thickness / 2.0
        right_face = 1.0 + thickness / 2.0
        source_gap = max(0.30 * wavelength, 12.0 * dx)
        source_x = max(left_face - source_gap, 0.4 + 2.0 * dx)
        left_monitor_x = 0.5 * (source_x + left_face)
        right_monitor_x = right_face + max(0.12, 8.0 * dx)
        nx = int(round((right_monitor_x + 0.42) / dx)) + 1
        config["grid"]["nx"] = nx
        config["source"]["x_index"] = int(round(source_x / dx))
        config["monitors"]["left_x_index"] = int(round(left_monitor_x / dx))
        config["monitors"]["right_x_index"] = int(round(right_monitor_x / dx))
    return config
