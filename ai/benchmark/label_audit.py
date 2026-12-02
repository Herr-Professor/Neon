"""Label-accuracy gates of the 2026-11-30 protocol amendment. Run BEFORE training.

  F2/F3  ID labels vs the continuous transfer matrix of the nominal structures
  F5/F6  ID labels vs re-solves of the same sample at dx/4 (seeded subset)
  all    distinct ID designs must have distinct permittivity maps

Gate: mean |label error| <= 5% of that label's ID standard deviation, plus the
protocol 1.3/1.4 absolute limits for F2/F3.

Usage: python -m ai.benchmark.label_audit --family F2 --profile final --build build_v02
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ai.benchmark.families import REPO_ROOT, families
from ai.benchmark.generate import _sample_request
from ai.benchmark.targets import compute_targets
from ai.benchmark.theory import nominal_transmission
from ai.utils import load_json, write_json

REL_GATE = 0.05
ABS_GATE = {"F2": 0.02, "F3": 0.03}
LABELS = {"F2": ["T", "R"], "F3": ["T", "R"], "F5": ["T", "R"], "F6": ["T", "R", "absorption_1tr"]}


def audit(family: str, dataset: Path, runs: Path, binary: Path, *, n_fine: int = 60, jobs: int = 6) -> dict[str, Any]:
    import h5py

    with h5py.File(dataset, "r") as handle:
        rows = [
            {"design_id": g.attrs["design_id"], "wavelength": float(g.attrs["wavelength"]),
             "params": json.loads(g.attrs["design_params"]), "targets": json.loads(g.attrs["targets"])}
            for g in handle["samples"].values() if g.attrs["ood_category"] == "id"
        ]
    report: dict[str, Any] = {"family": family, "dataset": dataset.as_posix(), "id_samples": len(rows), "labels": {}}

    # F4 scales its PML, not its cavity, per wavelength: one map per design is enough.
    digests: dict[str, str] = {}
    designs = sorted({r["design_id"] for r in rows})
    for design in designs if family != "F1" else []:
        payload = b"".join((runs / f"{design}_w00" / f"epsilon_{p}.csv").read_bytes() for p in ("real", "imag"))
        digests[design] = hashlib.sha256(payload).hexdigest()
    report["designs"], report["distinct_maps"] = len(digests), len(set(digests.values()))
    passed = len(set(digests.values())) == len(digests)

    if family in ("F2", "F3"):
        chosen = rows
        build = families()[family].build_structures
        reference = [nominal_transmission(build(r["params"]), r["wavelength"]) for r in rows]
    elif family in ("F5", "F6"):
        index = np.random.default_rng(0).choice(len(rows), size=min(n_fine, len(rows)), replace=False)
        chosen = [rows[i] for i in sorted(index)]
        reference = _fine_labels(family, chosen, binary, jobs)
    else:
        chosen, reference = [], []

    for label in LABELS.get(family, []):
        std = float(np.std([r["targets"][label] for r in rows]))
        error = np.abs(np.array([r["targets"][label] for r in chosen]) - np.array([x[label] for x in reference]))
        ok = bool(error.mean() <= REL_GATE * std and error.mean() <= ABS_GATE.get(family, np.inf))
        report["labels"][label] = {"n": len(error), "mean_error": float(error.mean()), "max_error": float(error.max()),
                                   "id_std": std, "relative": float(error.mean() / std), "passed": ok}
        passed = passed and ok
    report["passed"] = bool(passed)
    return report


def _fine_labels(family: str, rows: list[dict[str, Any]], binary: Path, jobs: int) -> list[dict[str, float]]:
    spec = families()[family]
    base = load_json(spec.base_config_path)

    def solve(row: dict[str, Any]) -> dict[str, float]:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            request = _sample_request(
                family=family, spec=spec, base_config=base, params=row["params"], wavelength=row["wavelength"],
                design_id="audit", split="audit", ood_category="audit", ood_source_family="", run_dir=run_dir,
                resolution_scale=4)
            write_json(run_dir / "config.json", request["config"])
            subprocess.run([str(binary), "--config", str(run_dir / "config.json")], check=True, capture_output=True)
            return compute_targets(family, run_dir, row["wavelength"], row["params"], request["config"])

    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(solve, rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--build", type=Path, default=REPO_ROOT / "build_v02")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output" / "neonbench")
    args = parser.parse_args()
    root = args.output / args.family
    report = audit(args.family, root / f"{args.family}_{args.profile}.h5", root / "runs", args.build.resolve() / "neon_run")
    write_json(root / f"label_audit_{args.profile}.json", report)
    print(json.dumps(report))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
