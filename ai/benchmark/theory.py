"""Continuous normal-incidence theory for the NOMINAL structures of a sample
(no grid involved). Used to check labels against what their features describe."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def nominal_layers(structures: list[dict[str, Any]]) -> list[tuple[complex, float]]:
    """(permittivity, thickness) from the first to the last face along x; gaps are
    background (1.0) and later structures overwrite earlier ones, as in the solver."""
    spans = []
    for s in structures:
        if s["type"] != "rectangle":
            raise ValueError("nominal_layers supports rectangles only")
        eps = s["permittivity"]
        eps = complex(eps["real"], eps.get("imag", 0.0)) if isinstance(eps, dict) else complex(eps)
        half = 0.5 * s["size"][0]
        spans.append((s["center"][0] - half, s["center"][0] + half, eps))
    cuts = sorted({edge for lo, hi, _ in spans for edge in (lo, hi)})
    layers = []
    for lo, hi in zip(cuts, cuts[1:]):
        value = 1.0 + 0.0j
        for a, b, eps in spans:
            if a < 0.5 * (lo + hi) < b:
                value = eps
        layers.append((value, hi - lo))
    return layers


def nominal_transmission(structures: list[dict[str, Any]], wavelength: float) -> dict[str, float]:
    k0 = 2.0 * math.pi / wavelength
    m = np.eye(2, dtype=complex)
    for eps, thickness in nominal_layers(structures):
        k = k0 * np.sqrt(eps)
        m = np.array([[np.cos(k * thickness), np.sin(k * thickness) / k],
                      [-k * np.sin(k * thickness), np.cos(k * thickness)]]) @ m
    a = np.array([[m[0, 0] - 1j * k0 * m[0, 1], -1.0], [m[1, 0] - 1j * k0 * m[1, 1], -1j * k0]])
    b = -np.array([m[0, 0] + 1j * k0 * m[0, 1], m[1, 0] + 1j * k0 * m[1, 1]])
    r, t = np.linalg.solve(a, b)
    return {"T": float(abs(t) ** 2), "R": float(abs(r) ** 2)}
