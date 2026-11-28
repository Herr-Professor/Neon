"""NeonBench v0.1 dataset generator.

Usage:
  .venv/bin/python -m ai.benchmark.generate --family F2 --profile smoke --jobs 4
  .venv/bin/python -m ai.benchmark.generate --family F2 --profile dev --jobs 8
  .venv/bin/python -m ai.benchmark.generate --family F2 --profile final --configs-only

Pipeline: sample designs -> split assignment (design identity, 60/20/20) ->
per-sample configs -> parallel solver runs in isolated directories -> quality
gates -> parent-only HDF5 assembly -> provenance stamping -> verification.

Resume: completed runs (marker file with matching sample config hash) are
skipped; the dataset HDF5 is rebuilt from the surviving run directories.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ai.benchmark.families import (
    ID_SPLIT,
    OOD_PROFILES,
    PROFILES,
    REPO_ROOT,
    FamilySpec,
    build_sample_config,
    families,
    family_wavelengths,
)
from ai.benchmark.ids import compute_ids
from ai.benchmark.ood import (
    OOD_CATEGORIES,
    applicability_matrix,
    ood_profile_counts,
    ood_wavelengths,
    sample_ood_designs,
)
from ai.benchmark.provenance import build_provenance, config_hash
from ai.benchmark.quality import check_sample, energy_balance_violation
from ai.benchmark.splits import assign_splits, split_manifest
from ai.benchmark.storage import stamp_dataset, store_sample, verify_dataset
from ai.benchmark.targets import compute_targets
from ai.utils import load_json, write_json


def _sample_request(
    *,
    family: str,
    spec: FamilySpec,
    base_config: dict[str, Any],
    params: dict[str, float],
    wavelength: float,
    design_id: str,
    split: str,
    ood_category: str,
    ood_source_family: str,
    run_dir: Path,
    resolution_scale: int = 1,
    pml_scale_cells: int | None = None,
) -> dict[str, Any]:
    config = build_sample_config(
        spec,
        base_config,
        params,
        wavelength,
        output_directory=run_dir.as_posix(),
        case_name=f"{family}_{design_id}",
        pml_scale_cells=pml_scale_cells,
    )
    if resolution_scale != 1:
        config["grid"]["dx"] = config["grid"]["dx"] / resolution_scale
        config["grid"]["dy"] = config["grid"]["dy"] / resolution_scale
        config["grid"]["nx"] = (config["grid"]["nx"] - 1) * resolution_scale + 1
        config["grid"]["ny"] = (config["grid"]["ny"] - 1) * resolution_scale + 1
        for key in ("x_index", "y_min_index", "y_max_index"):
            config["source"][key] = config["source"][key] * resolution_scale
        for key in ("left_x_index", "right_x_index", "y_min_index", "y_max_index"):
            config["monitors"][key] = config["monitors"][key] * resolution_scale
        pml = config["physics"]["absorbing_layer"]["pml"]
        pml["cells"] = pml["cells"] * resolution_scale
    resolution = float(config["grid"]["dx"])
    identifiers = compute_ids(family, params, wavelength, resolution, config)
    request = {
        "family": family,
        "solve_family": family,
        "design_id": design_id,
        "split": split,
        "ood_category": ood_category,
        "ood_source_family": ood_source_family,
        "params": params,
        "wavelength": wavelength,
        "resolution": resolution,
        "run_dir": run_dir,
        "config": config,
        "config_hash": config_hash(config),
        "identifiers": identifiers,
    }
    return request


def ood_category_seed(seed: int, category_index: int) -> int:
    """Seed for one OOD category's design stream, disjoint from the ID stream
    (which uses ``seed`` itself)."""
    return int(seed) * 1000 + 101 * (category_index + 1)


def _request_fingerprint(request: dict[str, Any]) -> dict[str, str]:
    identifiers = request["identifiers"]
    return {
        "sample_id": identifiers.sample_id,
        "simulation_id": identifiers.simulation_id,
        "config_hash": request["config_hash"],
    }


def _run_one(request: dict[str, Any], binary: Path, repo_root: Path) -> dict[str, Any]:
    identifiers = request["identifiers"]
    run_dir = request["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    write_json(config_path, request["config"])

    marker_path = run_dir / ".neonbench_meta.json"
    completed = False
    if marker_path.exists():
        try:
            marker = json.loads(marker_path.read_text())
            if marker.get("sample_id") == identifiers.sample_id and marker.get(
                "config_hash"
            ) == request["config_hash"]:
                completed = True
        except Exception:
            completed = False

    exit_code = 0
    if not completed:
        result = subprocess.run(
            [str(binary), "--config", str(config_path)],
            capture_output=True,
            text=True,
            cwd=str(repo_root),
        )
        exit_code = result.returncode
        (run_dir / "stdout.log").write_text(result.stdout)
        (run_dir / "stderr.log").write_text(result.stderr)
        write_json(marker_path, _request_fingerprint(request))
    return {"request": request, "exit_code": exit_code}


def build_sample_requests(
    *,
    family: str,
    profile: str,
    seed: int,
    output_root: Path,
    include_ood: bool,
    configs_only: bool,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    spec = families()[family]
    base_config = load_json(spec.base_config_path)
    rng = np.random.default_rng(seed)

    n_designs = PROFILES[profile]["designs"] if not configs_only else PROFILES["final"]["designs"]
    params_list = []
    for index in range(n_designs):
        params: dict[str, float] = {}
        for name, domain in spec.design_params.items():
            if name == "m":
                params[name] = float(rng.choice((1, 2)))
            else:
                params[name] = float(rng.uniform(domain.min_value, domain.max_value))
        params_list.append(params)

    design_ids = [f"{family}_design_{index:05d}" for index in range(n_designs)]
    split_assignments = assign_splits(family, design_ids, ID_SPLIT, seed)
    manifest = split_manifest(split_assignments, family=family, seed=seed, ratios=ID_SPLIT)

    requests: list[dict[str, Any]] = []
    runs_root = output_root / family / "runs"
    configs_root = output_root / family / "configs"
    for index, (design_id, params) in enumerate(zip(design_ids, params_list)):
        split = split_assignments[design_id]
        wavelengths = family_wavelengths(spec, params)
        for position, wavelength in enumerate(wavelengths):
            run_dir = runs_root / f"{design_id}_w{position:02d}"
            if configs_only:
                run_dir = configs_root / f"{design_id}_w{position:02d}"
            requests.append(
                _sample_request(
                    family=family,
                    spec=spec,
                    base_config=base_config,
                    params=params,
                    wavelength=wavelength,
                    design_id=design_id,
                    split=split,
                    ood_category="id",
                    ood_source_family="",
                    run_dir=run_dir,
                )
            )

    ood_manifest: dict[str, Any] = {"included": False, "categories": {}}
    if include_ood and not configs_only:
        ood_counts = ood_profile_counts(profile)
        ood_manifest["included"] = True
        for category_index, (category, count) in enumerate(ood_counts.items()):
            if count <= 0:
                continue
            ood_manifest["categories"][category] = count
            # Independent stream per category. (Previously every category reused
            # one seed, so e.g. F1 far_parameter and material_shift drew identical
            # designs and their sample ids collided.)
            ood_seed = ood_category_seed(seed, category_index)
            ood_manifest.setdefault("category_seeds", {})[category] = ood_seed
            designs = sample_ood_designs(family, category, count, seed=ood_seed)
            ood_design_ids = [f"{family}_ood_{category}_{j:04d}" for j in range(count)]
            for design_id, params in zip(ood_design_ids, designs):
                # Geometry shift: the design comes from another (source) family's
                # space and is solved under that family's geometry and wavelength
                # policy, but recorded in this family's dataset.
                source_family = params.pop("_source_family", "") if category == "geometry_shift" else ""
                solve_spec = families()[source_family] if source_family else spec
                solve_config = load_json(solve_spec.base_config_path) if source_family else base_config
                # F4 targets (peak location, peak T) are per design and need the
                # full resonance probe scan, so F4-solved OOD designs keep every
                # probe; only F4 wavelength_shift probes off-resonance by design
                # (and so carries per-sample observables, not per-design targets).
                f4_scan = solve_spec.key == "F4" and category != "wavelength_shift"
                if source_family or f4_scan:
                    wavelengths = family_wavelengths(solve_spec, params)
                else:
                    wavelengths = ood_wavelengths(family, params)
                if not f4_scan:
                    wavelengths = wavelengths[:2]
                for position, wavelength in enumerate(wavelengths):
                    run_dir = runs_root / f"{design_id}_w{position:02d}"
                    resolution_scale = 2 if category == "resolution_shift" else 1
                    request = _sample_request(
                        family=family,
                        spec=solve_spec,
                        base_config=solve_config,
                        params=params,
                        wavelength=wavelength,
                        design_id=design_id,
                        split="ood",
                        ood_category=category,
                        ood_source_family=source_family,
                        run_dir=run_dir,
                        resolution_scale=resolution_scale,
                    )
                    if source_family:
                        request["solve_family"] = source_family
                    requests.append(request)

    matrix = applicability_matrix()
    return requests, split_assignments, {
        "split_manifest": manifest,
        "ood_manifest": ood_manifest,
        "applicability_matrix": matrix,
    }


def generate(  # noqa: C901
    *,
    family: str,
    profile: str,
    jobs: int,
    root: Path,
    build_dir: Path,
    output_root: Path,
    seed: int,
    include_ood: bool,
    configs_only: bool,
) -> dict[str, Any]:
    binary = build_dir / "neon_run"
    if not binary.exists():
        raise RuntimeError(f"neon_run not found at {binary}")
    spec = families()[family]
    requests, split_assignments, manifests = build_sample_requests(
        family=family,
        profile=profile,
        seed=seed,
        output_root=output_root,
        include_ood=include_ood,
        configs_only=configs_only,
    )

    if configs_only:
        written = 0
        for request in requests:
            write_json(request["run_dir"] / "config.json", request["config"])
            written += 1
        return {"family": family, "profile": profile, "configs_only": True,
                "num_configs": written}

    results = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_run_one, request, binary, root): request for request in requests
        }
        for future in as_completed(futures):
            results.append(future.result())

    config_hashes: dict[str, str] = {}
    passed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for result in results:
        request = result["request"]
        run_dir = request["run_dir"]
        ok, violations = check_sample(
            request["solve_family"],
            run_dir,
            exit_code=result["exit_code"],
            wavelength=request["wavelength"],
            grid=request["config"],
        )
        identifiers = request["identifiers"]
        config_hashes[identifiers.sample_id] = request["config_hash"]
        if not ok:
            failed.append({
                "sample_id": identifiers.sample_id,
                "design_id": request["design_id"],
                "ood_category": request["ood_category"],
                "violations": violations,
            })
            continue
        passed.append(request)

    if not passed:
        raise RuntimeError(
            f"{family}: no samples passed the quality gates "
            f"({len(failed)} failed: {failed[:2]})"
        )

    dataset_path = output_root / family / f"{family}_{profile}.h5"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists():
        dataset_path.unlink()

    # F4 targets need the probe set per design: collect probe runs per design.
    # Applies to ID and OOD designs alike (previously ID only, so F4 had no OOD
    # targets); a scan needs >= 3 passed probes for the parabolic peak refinement.
    probe_groups: dict[str, list[tuple[float, Path]]] = {}
    for request in passed:
        if request["solve_family"] != "F4" or (
            request["ood_category"] == "wavelength_shift" and not request["ood_source_family"]
        ):
            continue
        probe_groups.setdefault(request["design_id"], []).append(
            (request["wavelength"], request["run_dir"])
        )
    for probe_list in probe_groups.values():
        probe_list.sort(key=lambda item: item[0])

    for request in passed:
        identifiers = request["identifiers"]
        run_dir = request["run_dir"]
        probe_runs = None
        group = probe_groups.get(request["design_id"])
        if request["solve_family"] == "F4" and group and len(group) >= 3:
            probe_runs = group
        targets = compute_targets(
            request["solve_family"],
            run_dir,
            request["wavelength"],
            request["params"],
            request["config"],
            probe_runs=probe_runs,
        )
        balance = energy_balance_violation(request["solve_family"], targets)
        if balance is not None:
            failed.append({
                "sample_id": identifiers.sample_id,
                "design_id": request["design_id"],
                "ood_category": request["ood_category"],
                "violations": [balance],
            })
            continue
        metrics = {
            "exit_code": 0,
            "resolution": request["resolution"],
            "wavelength": request["wavelength"],
        }
        store_sample(
            dataset_path,
            family=family,
            sample_id=identifiers.sample_id,
            physical_design_id=identifiers.physical_design_id,
            simulation_id=identifiers.simulation_id,
            design_id=request["design_id"],
            split=request["split"],
            ood_category=request["ood_category"],
            ood_source_family=request["ood_source_family"],
            wavelength=request["wavelength"],
            resolution=request["resolution"],
            field_mode=spec.field_mode,
            design_params=request["params"],
            metrics=metrics,
            targets=targets,
            config_hash=request["config_hash"],
            quality="passed",
            run_dir=run_dir,
            grid=request["config"],
            profile=profile,
        )

    seeds = {"design_seed": seed}
    provenance = build_provenance(
        binary=binary, root=root, config_hashes=config_hashes, seeds=seeds
    )
    stamp_dataset(
        dataset_path,
        family=family,
        profile=profile,
        provenance=provenance,
        split_manifest=manifests["split_manifest"],
        failed_cases=failed,
    )

    violations = verify_dataset(
        dataset_path, binary=binary, root=root, expected_family=family
    )
    if violations:
        raise RuntimeError(f"dataset verification failed: {violations}")

    return {
        "family": family,
        "profile": profile,
        "dataset": dataset_path.as_posix(),
        "num_requests": len(requests),
        "num_passed": len(passed),
        "num_failed": len(failed),
        "failed": failed[:10],
        "split_counts": manifests["split_manifest"]["counts"],
        "ood_manifest": manifests["ood_manifest"],
        "verification": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NeonBench v0.1 generator")
    parser.add_argument("--family", required=True, choices=list(families()))
    parser.add_argument("--profile", required=True, choices=list(PROFILES))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--output", type=Path, default=Path("output/neonbench"))
    parser.add_argument("--ood", action="store_true", help="include OOD sets")
    parser.add_argument(
        "--configs-only",
        action="store_true",
        help="write the final-profile sample configs without solving",
    )
    args = parser.parse_args()

    output_root = args.output if args.output.is_absolute() else args.root / args.output
    build_dir = args.build if args.build.is_absolute() else args.root / args.build
    summary = generate(
        family=args.family,
        profile=args.profile,
        jobs=args.jobs,
        root=args.root,
        build_dir=build_dir,
        output_root=output_root,
        seed=args.seed,
        include_ood=args.ood,
        configs_only=args.configs_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
