"""Design-identity splits for NeonBench v0.1.

Splits are assigned at the physical-design level (60/20/20 train/val/test);
multiple wavelengths of one design never span train and test.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

ID_SPLIT_ORDER = ("train", "val", "test")


def _stable_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _split_sequence(total: int, ratios: dict[str, float]) -> list[str]:
    raw_counts = [ratios[key] * total for key in ID_SPLIT_ORDER]
    counts = [int(np.floor(value)) for value in raw_counts]
    remainder = total - sum(counts)
    fractional_order = sorted(
        range(len(ID_SPLIT_ORDER)),
        key=lambda idx: raw_counts[idx] - counts[idx],
        reverse=True,
    )
    for idx in fractional_order[:remainder]:
        counts[idx] += 1
    sequence: list[str] = []
    for key, count in zip(ID_SPLIT_ORDER, counts):
        sequence.extend([key] * count)
    return sequence


def assign_splits(
    family: str,
    design_keys: list[str],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """design_keys -> split assignment, deterministic in (family, keys, ratios, seed)."""
    rng = np.random.default_rng(seed)
    sequence = _split_sequence(len(design_keys), ratios)
    permutation = rng.permutation(len(design_keys))
    return {
        design_keys[position]: sequence[index]
        for position, index in enumerate(permutation)
    }


def split_manifest(
    assignments: dict[str, str],
    *,
    family: str,
    seed: int,
    ratios: dict[str, float],
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for split in ID_SPLIT_ORDER:
        counts[split] = sum(1 for value in assignments.values() if value == split)
    checksum = hashlib.sha256(
        _stable_json({"family": family, "seed": seed, "ratios": ratios, "assignments": assignments})
    ).hexdigest()
    return {
        "family": family,
        "seed": seed,
        "ratios": ratios,
        "counts": counts,
        "assignments": assignments,
        "checksum": checksum,
    }


def verify_split_manifest(manifest: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    checksum = hashlib.sha256(
        _stable_json({
            "family": manifest["family"],
            "seed": manifest["seed"],
            "ratios": manifest["ratios"],
            "assignments": manifest["assignments"],
        })
    ).hexdigest()
    if checksum != manifest.get("checksum"):
        violations.append("split manifest checksum mismatch")
    total = len(manifest["assignments"])
    if total != sum(manifest["counts"].values()):
        violations.append("split counts do not sum to design count")
    return violations
