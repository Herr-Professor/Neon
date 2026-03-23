from __future__ import annotations

from typing import Any

from ai.utils import safe_ratio

LEGACY_SCALAR_TARGET_COLUMNS = [
    "normalized_transmission",
    "normalized_reflection",
    "normalized_peak_intensity",
]

BENCHMARK_SCALAR_TARGET_COLUMNS = [
    "benchmark_normalized_transmission",
    "benchmark_normalized_reflection",
    "normalized_peak_intensity",
]


def benchmark_normalization_from_proxies(
    transmission_proxy: float,
    reflection_proxy: float,
) -> dict[str, float]:
    total_proxy = transmission_proxy + reflection_proxy
    return {
        "benchmark_proxy_total": total_proxy,
        "benchmark_normalized_transmission": safe_ratio(transmission_proxy, total_proxy),
        "benchmark_normalized_reflection": safe_ratio(reflection_proxy, total_proxy),
    }


def benchmark_normalization_from_legacy(
    normalized_transmission: float,
    normalized_reflection: float,
) -> dict[str, float]:
    total_proxy = normalized_transmission + normalized_reflection
    return {
        "benchmark_proxy_total": total_proxy,
        "benchmark_normalized_transmission": safe_ratio(normalized_transmission, total_proxy),
        "benchmark_normalized_reflection": safe_ratio(normalized_reflection, total_proxy),
    }


def target_set_registry() -> dict[str, Any]:
    return {
        "legacy_proxy_targets": {
            "columns": LEGACY_SCALAR_TARGET_COLUMNS,
            "note": (
                "Legacy slab targets built from monitor proxies normalized by a homogeneous reference. "
                "These remain useful for continuity with earlier Neon experiments."
            ),
        },
        "benchmark_scalar_targets": {
            "columns": BENCHMARK_SCALAR_TARGET_COLUMNS,
            "note": (
                "Benchmark-facing slab targets that closure-normalize the coupled transmission and "
                "reflection proxy pair. This is only intended for the current lossless scalar "
                "normal-incidence slab benchmark."
            ),
        },
    }
