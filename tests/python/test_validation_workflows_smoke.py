from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.benchmark.slab_normalization import benchmark_normalization_from_legacy, benchmark_normalization_from_proxies


def run_script(repo_root: Path, *args: str) -> None:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(repo_root) if not existing_pythonpath else f"{repo_root}:{existing_pythonpath}"
    )
    subprocess.run(
        [sys.executable, *args],
        cwd=repo_root,
        check=True,
        env=environment,
    )


def run_command(repo_root: Path, *args: str) -> None:
    subprocess.run(
        [*args],
        cwd=repo_root,
        check=True,
    )


def main() -> None:
    repo_root = Path(sys.argv[1]).resolve()
    build_dir = Path(sys.argv[2]).resolve()

    normalized = benchmark_normalization_from_proxies(1.2, 0.3)
    proxy_total = normalized["benchmark_proxy_total"]
    benchmark_t = normalized["benchmark_normalized_transmission"]
    benchmark_r = normalized["benchmark_normalized_reflection"]
    if not math.isclose(proxy_total, 1.5, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"Unexpected proxy total: {proxy_total}")
    if not math.isclose(benchmark_t, 0.8, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"Unexpected benchmark transmission: {benchmark_t}")
    if not math.isclose(benchmark_r, 0.2, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"Unexpected benchmark reflection: {benchmark_r}")

    normalized = benchmark_normalization_from_legacy(1.2, 0.3)
    proxy_total = normalized["benchmark_proxy_total"]
    benchmark_t = normalized["benchmark_normalized_transmission"]
    benchmark_r = normalized["benchmark_normalized_reflection"]
    if not math.isclose(proxy_total, 1.5, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"Unexpected legacy-derived proxy total: {proxy_total}")
    if not math.isclose(benchmark_t + benchmark_r, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError("Benchmark-facing normalization should close to unity.")

    run_command(repo_root, str(build_dir / "neon_run"), "--config", "examples/configs/case_b_dielectric_slab.json")
    run_script(repo_root, "tests/python/tmm_comparison.py")

    summary_path = repo_root / "output/validation/tmm_comparison_summary.csv"
    with summary_path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError("Expected TMM comparison rows.")

    required_columns = [
        "legacy_neon_T",
        "legacy_neon_R",
        "benchmark_neon_T",
        "benchmark_neon_R",
        "legacy_delta_T",
        "legacy_delta_R",
        "benchmark_delta_T",
        "benchmark_delta_R",
        "legacy_mean_signed_delta_T",
        "legacy_mean_signed_delta_R",
        "benchmark_mean_signed_delta_T",
        "benchmark_mean_signed_delta_R",
    ]
    for column in required_columns:
        if column not in rows[0]:
            raise AssertionError(f"TMM summary is missing {column}.")

    legacy_mae_t = sum(abs(float(row["legacy_delta_T"])) for row in rows) / len(rows)
    legacy_mae_r = sum(abs(float(row["legacy_delta_R"])) for row in rows) / len(rows)
    benchmark_mae_t = sum(abs(float(row["benchmark_delta_T"])) for row in rows) / len(rows)
    benchmark_mae_r = sum(abs(float(row["benchmark_delta_R"])) for row in rows) / len(rows)

    if benchmark_mae_t >= legacy_mae_t:
        raise AssertionError(
            f"Expected benchmark transmission MAE to improve over legacy normalization: {benchmark_mae_t} >= {legacy_mae_t}"
        )
    if benchmark_mae_r >= legacy_mae_r:
        raise AssertionError(
            f"Expected benchmark reflection MAE to improve over legacy normalization: {benchmark_mae_r} >= {legacy_mae_r}"
        )


if __name__ == "__main__":
    main()
