"""OOD taxonomy and sampling for NeonBench v0.1.

Oblique incidence is ``deferred_unsupported`` for every family (oblique waves
are not ring eigenmodes without a Bloch phase or a commensurate transverse
wavenumber; the validated observable pipeline is normal-incidence only).
Geometry shift is implemented as cross-family held-out sets: samples from
another family's design space solved under that family's base geometry, labeled
and disjoint by design identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ai.benchmark.families import (
    OOD_PROFILES,
    FamilySpec,
    PROFILES,
    ParameterRange,
    families,
)

NEAR_SHIFT = 0.15  # near_parameter: up to 15% of the range outside; far_parameter: 15-50%

OOD_CATEGORIES = (
    "near_parameter",
    "far_parameter",
    "material_shift",
    "wavelength_shift",
    "resolution_shift",
    "geometry_shift",
)


def applicability_matrix() -> dict[str, dict[str, str]]:
    """family -> category -> "applicable" | "deferred_unsupported" (with reason)."""
    matrix: dict[str, dict[str, str]] = {}
    for key, spec in families().items():
        matrix[key] = {}
        for category in OOD_CATEGORIES:
            if category == "geometry_shift":
                matrix[key][category] = "applicable (cross-family held-out)"
                continue
            if category == "resolution_shift":
                matrix[key][category] = "applicable (same design, different dx)"
                continue
            # Parameter/material/wavelength shifts need at least one continuous
            # design parameter or an ID wavelength grid; F4's probes are tied to
            # lambda_res, so wavelength shift applies to its probe set instead.
            if category == "wavelength_shift" and not spec.wavelengths:
                matrix[key][category] = "applicable (probe-set extension)"
                continue
            matrix[key][category] = "applicable"
        matrix[key]["source_incidence"] = (
            "deferred_unsupported: oblique waves are not ring eigenmodes without a "
            "Bloch phase or commensurate transverse wavenumber; validated "
            "observables are normal-incidence only (protocol section 1)."
        )
    return matrix


def _outside_shift(value: float, rng: np.random.Generator, lo: float, hi: float,
                   max_shift: float, min_shift: float = 0.0) -> float:
    """Sample a value between min_shift and max_shift (fractions of the range)
    outside [lo, hi]."""
    width = hi - lo
    direction = 1.0 if rng.uniform() < 0.5 else -1.0
    amount = rng.uniform(min_shift, max_shift) * width
    if direction > 0:
        return hi + amount
    return lo - amount


def is_strictly_positive(name: str) -> bool:
    """Geometric sizes and the loss term must stay > 0 to describe the design the
    solver actually builds (a negative thickness is an absent slab, a negative
    radius is drawn as |r|, and epsilon_imag < 0 is a gain medium)."""
    return name.startswith("thickness") or name == "radius" or name == "epsilon_imag"


def physical_floor(family: str, name: str, domain: ParameterRange) -> float:
    """Lowest admissible OOD value of a strictly positive parameter: half the ID
    minimum, and for sizes at least one grid cell of the family base grid."""
    floor = 0.5 * domain.min_value
    if name != "epsilon_imag":
        import json

        dx = float(json.loads(families()[family].base_config_path.read_text())["grid"]["dx"])
        floor = max(floor, dx)
    return floor


def sample_design(family: str, rng: np.random.Generator, *, outside: float = 0.0,
                  min_outside: float = 0.0, material_only: bool = False) -> dict[str, float]:
    """Sample a design from the family domain; ``outside`` shifts sampled values
    outside the bounds by ``min_outside`` to ``outside`` fractions of the range.
    With ``material_only``, only the permittivity parameter is shifted.

    A strictly positive parameter whose downward shift would fall below its
    physical floor is reflected to the same shift above the range instead
    (2026-11-15 fix: far/near shifts produced negative thickness/radius and
    epsilon_imag, i.e. designs whose labels belonged to a different geometry)."""
    spec: FamilySpec = families()[family]
    params: dict[str, float] = {}
    for name, domain in spec.design_params.items():
        if name == "m":
            params[name] = float(rng.choice((1, 2)))
            continue
        value = rng.uniform(domain.min_value, domain.max_value)
        shift = outside > 0.0 and (not material_only or "epsilon" in name)
        if shift:
            value = _outside_shift(value, rng, domain.min_value, domain.max_value, outside, min_outside)
            if is_strictly_positive(name) and value < physical_floor(family, name, domain):
                value = domain.max_value + (domain.min_value - value)
        params[name] = float(value)
    return params


def sample_ood_designs(
    family: str,
    category: str,
    count: int,
    seed: int,
) -> list[dict[str, float]]:
    """Sample OOD designs for one category. Wavelength-shift designs live in the
    ID domain (they are evaluated outside the ID wavelength grid instead)."""
    spec = families()[family]
    rng = np.random.default_rng(seed)
    if category == "near_parameter":
        return [sample_design(family, rng, outside=NEAR_SHIFT) for _ in range(count)]
    if category == "far_parameter":
        # 15-50% outside, disjoint from near_parameter (0-15%). Amended 2026-12-02:
        # far previously drew 0-50% and so contained the near band.
        return [sample_design(family, rng, outside=0.5, min_outside=NEAR_SHIFT) for _ in range(count)]
    if category == "material_shift":
        return [sample_design(family, rng, outside=0.5, material_only=True) for _ in range(count)]
    if category == "wavelength_shift":
        return [sample_design(family, rng, outside=0.0) for _ in range(count)]
    if category == "resolution_shift":
        return [sample_design(family, rng, outside=0.0) for _ in range(count)]
    if category == "geometry_shift":
        # Cross-family held-out: pick a different family at random, sample from
        # its domain. The samples are solved under the *source* family's geometry.
        others = [key for key in families() if key != family]
        source = others[int(rng.integers(0, len(others)))]
        designs = [sample_design(source, rng, outside=0.0) for _ in range(count)]
        for design in designs:
            design["_source_family"] = source
        return designs
    raise ValueError(f"unknown OOD category: {category}")


def ood_wavelengths(family: str, params: dict[str, float]) -> list[float]:
    """Wavelength sets for OOD samples per category."""
    spec = families()[family]
    grid = spec.wavelengths
    if family == "F4":
        from ai.benchmark.families import resonance_wavelength
        lam_res = resonance_wavelength(params)
        return [round(lam_res * 0.90, 6), round(lam_res * 1.10, 6)]
    if len(grid) < 4:
        return grid
    return [grid[0] - 0.5 * (grid[1] - grid[0]), grid[-1] + 0.5 * (grid[1] - grid[0])]


def ood_profile_counts(profile: str) -> dict[str, int]:
    return dict(OOD_PROFILES[profile])


def profile_design_count(profile: str, family: str) -> int:
    count = PROFILES[profile]["designs"]
    if profile == "dev":
        # Dev runs are currently staged F2-only; other families keep their
        # smoke-scale footprint until qualified.
        return count if family == "F2" else OOD_PROFILES["smoke"]["near_parameter"]
    return count
