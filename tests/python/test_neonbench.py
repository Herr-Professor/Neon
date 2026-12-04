"""NeonBench published-artifact verification (25th CTest entry).

Hard checks (failure -> exit 1):
  1. output/neonbench/<F>/<F>_smoke.h5 exists for all six families and
     passes storage.verify_dataset (provenance, split manifest, sample
     integrity, no quarantined samples).
  2. F6 label quality: A_vol / (1 - T - R) within 2% for every sample
     (regression gate for the 2*dx central-difference normalization fix).
  3. Every sample stores a complete finite target set (T/R/A for the
     absorbing family, lambda_resonance for F4, physical bounds for F1-F3).

Soft check (warning only):
  4. The latest published qualification matrix shows every row passed.
     Not hard-gated: the full qualification sweep (~1 h) is a publish step,
     not part of the CTest run; absence is reported as a warning.

Usage: python test_neonbench.py <repo_root> [<build_dir>]
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6")
QUALIFICATION_DIR = REPO_ROOT / "output" / "neonbench" / "qualification"


def check_family_dataset(family: str, build_dir: Path, violations: list[str]) -> None:
    from ai.benchmark.storage import verify_dataset

    dataset_path = REPO_ROOT / "output" / "neonbench" / family / f"{family}_smoke.h5"
    if not dataset_path.exists():
        violations.append(
            f"missing dataset {dataset_path} (regenerate with: "
            f".venv/bin/python -m ai.benchmark.generate --family {family} "
            f"--profile smoke --jobs 4 --build build)"
        )
        return
    import h5py

    binary = build_dir / "neon_run"
    dataset_violations = verify_dataset(
        dataset_path, binary=binary if binary.exists() else REPO_ROOT / "build" / "neon_run",
        root=REPO_ROOT, expected_family=family,
    )
    violations.extend(f"{family}: {v}" for v in dataset_violations)

    with h5py.File(dataset_path, "r") as handle:
        samples = handle["samples"]
        if len(samples) == 0:
            violations.append(f"{family}: dataset contains no samples")
            return
        for sample_id in samples:
            group = samples[sample_id]
            targets = json.loads(group.attrs.get("targets", "{}"))
            if family == "F6":
                absorption_1tr = targets.get("absorption_1tr")
                a_vol = targets.get("A_vol")
                if absorption_1tr is None or a_vol is None:
                    violations.append(f"F6/{sample_id}: missing A_vol/absorption_1tr targets")
                elif absorption_1tr > 1e-9:
                    balance = a_vol / absorption_1tr
                    if not 0.98 <= balance <= 1.02:
                        violations.append(
                            f"F6/{sample_id}: A_vol/(1-T-R) = {balance:.4f} outside [0.98, 1.02]"
                        )
            elif family == "F4":
                if not np.isfinite(targets.get("lambda_resonance", np.nan)):
                    violations.append(f"F4/{sample_id}: missing lambda_resonance target")
                if not (0 < targets.get("T_max", 0) <= 1.0):
                    violations.append(f"F4/{sample_id}: T_max out of physical bounds")
            elif family == "F1":
                if not np.isfinite(targets.get("k_eff", np.nan)) or not np.isfinite(
                    targets.get("phase_error", np.nan)
                ):
                    violations.append(f"F1/{sample_id}: missing k_eff/phase_error targets")
            else:
                t, r = targets.get("T"), targets.get("R")
                if t is None or r is None:
                    violations.append(f"{family}/{sample_id}: missing T/R targets")
                elif not (0 <= t <= 1.0 and 0 <= r <= 1.0 and np.isfinite(t + r)):
                    violations.append(f"{family}/{sample_id}: T/R out of physical bounds")


def check_qualification_matrix() -> None:
    if not QUALIFICATION_DIR.exists():
        warnings.warn(
            f"qualification directory {QUALIFICATION_DIR} missing; run "
            ".venv/bin/python -m ai.benchmark.qualification --all --build build "
            "to publish the qualification matrix"
        )
        return
    matrices = sorted(QUALIFICATION_DIR.glob("qualification_matrix.csv"))
    if not matrices:
        warnings.warn("no qualification_matrix.csv published in " + str(QUALIFICATION_DIR))
        return
    matrix = matrices[-1]
    rows = matrix.read_text().strip().splitlines()[1:]
    failed = [line for line in rows if line.split(",")[2] == "False"]
    if failed:
        warnings.warn(f"latest qualification matrix {matrix.name} has failed rows: {failed}")
    else:
        print(f"qualification matrix OK ({matrix.name}): {len(rows)} rows all passed")


def main() -> None:
    repo_root = Path(sys.argv[1]).resolve()
    build_dir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else repo_root / "build"

    violations: list[str] = []
    for family in FAMILIES:
        check_family_dataset(family, build_dir, violations)
    check_qualification_matrix()

    if violations:
        print(f"neonbench artifact verification FAILED: {len(violations)} violation(s)")
        for violation in violations:
            print(f"  - {violation}")
        sys.exit(1)
    print("neonbench artifact verification OK: 6 datasets, F6 labels, F4/F1-F3 targets")
    sys.exit(0)


if __name__ == "__main__":
    main()
