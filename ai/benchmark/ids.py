"""Identity scheme for NeonBench v0.1.

- physical_design_id: geometry + material only (no wavelength, no resolution).
- sample_id: physical design + wavelength + source + resolution.
- simulation_id: sha256 of the canonical per-sample config (executable-independent).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


def _stable_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def design_id(family: str, index: int) -> str:
    return f"{family}_design_{index:05d}"


def physical_design_id(family: str, params: dict[str, Any]) -> str:
    digest = hashlib.sha256(_stable_json({"family": family, "params": params})).hexdigest()[:16]
    return f"{family}_p_{digest}"


def sample_id(family: str, params: dict[str, Any], wavelength: float, resolution: float) -> str:
    digest = hashlib.sha256(
        _stable_json({
            "family": family,
            "params": params,
            "wavelength": round(float(wavelength), 9),
            "resolution": round(float(resolution), 9),
        })
    ).hexdigest()[:16]
    return f"{family}_s_{digest}"


@dataclass(frozen=True)
class Identifiers:
    physical_design_id: str
    sample_id: str
    simulation_id: str


def compute_ids(
    family: str,
    params: dict[str, Any],
    wavelength: float,
    resolution: float,
    canonical_config: dict[str, Any],
) -> Identifiers:
    """Compute the full identity triple; simulation_id binds the canonical config."""
    return Identifiers(
        physical_design_id=physical_design_id(family, params),
        sample_id=sample_id(family, params, wavelength, resolution),
        simulation_id=hashlib.sha256(_stable_json(canonical_config)).hexdigest(),
    )
