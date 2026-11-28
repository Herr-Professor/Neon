"""Regression tests for the NeonBench -> multi-seed study pipeline.

1. Generator request building (no solver): every family's dev+OOD request set
   has unique sample ids, independent per-category OOD seeds, and geometry-shift
   samples configured under their source family.
2. NeonBench HDF5 loader + multi-seed harness on a synthetic dataset: ID/OOD
   splits, design-level counts, skipped un-featurizable samples, every model and
   the seed ensemble produce finite metrics, and uncertainty columns are filled
   only for models with a predictive spread.

Usage: python test_study_pipeline.py <repo_root>
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def check_requests() -> None:
    from ai.benchmark.families import families
    from ai.benchmark.generate import build_sample_requests

    for family in families():
        requests, _, manifests = build_sample_requests(
            family=family, profile="final", seed=0, output_root=Path(tempfile.gettempdir()) / "nb_req",
            include_ood=True, configs_only=False,
        )
        ids = Counter(r["identifiers"].sample_id for r in requests)
        duplicates = [k for k, v in ids.items() if v > 1]
        assert not duplicates, f"{family}: duplicate sample ids {duplicates[:3]}"
        seeds = manifests["ood_manifest"]["category_seeds"]
        assert len(set(seeds.values())) == len(seeds), f"{family}: OOD categories share a seed {seeds}"
        assert 0 not in seeds.values(), f"{family}: an OOD category reuses the ID seed"
        for request in requests:
            _assert_probes_clear(family, request)
            _assert_physical(family, request)
            if request["ood_category"] != "geometry_shift":
                assert request["solve_family"] == family
                continue
            source = request["ood_source_family"]
            assert source and source != family, f"{family}: geometry shift without a foreign source"
            assert request["solve_family"] == source
            assert "_source_family" not in request["params"]
    print("request building OK for", ", ".join(families()))


def _assert_probes_clear(family: str, request: dict) -> None:
    """Source and monitors must sit in homogeneous background, outside the PML
    and every structure (regression: F2 thick slabs covered the left monitor)."""
    config = request["config"]
    grid = config["grid"]
    dx = grid["dx"]
    nx = grid["nx"]
    pml = config["physics"]["absorbing_layer"]["pml"]["cells"]
    probes = {
        "source": config["source"]["x_index"],
        "left monitor": config["monitors"]["left_x_index"],
        "right monitor": config["monitors"]["right_x_index"],
    }
    where = f"{family}/{request['ood_category']}/{request['design_id']}"
    for name, index in probes.items():
        assert pml <= index <= nx - 1 - pml, f"{where}: {name} inside the PML"
        x = grid.get("origin_x", 0.0) + index * dx
        for structure in config["structures"]:
            half = structure["size"][0] / 2 if structure["type"] == "rectangle" else structure["radius"]
            lo, hi = structure["center"][0] - half, structure["center"][0] + half
            assert not (lo - dx <= x <= hi + dx), f"{where}: {name} at x={x:.3f} inside structure [{lo:.3f}, {hi:.3f}]"


def _assert_physical(family: str, request: dict) -> None:
    """Every sampled design must be the geometry the solver builds: strictly
    positive sizes and loss (regression: OOD shifts gave negative values)."""
    from ai.benchmark.families import families
    from ai.benchmark.ood import is_strictly_positive, physical_floor

    solve_family = request["solve_family"]
    domains = families()[solve_family].design_params
    for name, value in request["params"].items():
        if name in domains and is_strictly_positive(name):
            floor = physical_floor(solve_family, name, domains[name])
            assert value >= floor - 1e-12, (
                f"{family}/{request['ood_category']}/{request['design_id']}: {name}={value} < floor {floor}"
            )


def check_f6_gate() -> None:
    from ai.benchmark.quality import energy_balance_violation

    assert energy_balance_violation("F6", {"absorption_1tr": 0.30, "A_vol": 0.301}) is None
    assert energy_balance_violation("F6", {"absorption_1tr": 0.30, "A_vol": 0.25}) is not None
    assert energy_balance_violation("F2", {}) is None
    print("F6 energy-balance gate OK")


def write_synthetic(path: Path) -> None:
    import h5py

    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as handle:
        handle.attrs["family"] = "F2"
        handle.attrs["profile"] = "synthetic"
        handle.attrs["provenance"] = json.dumps({"solver_binary_sha256": "synthetic"})
        samples = handle.create_group("samples")
        index = 0
        plan = [("train", "id", 12), ("val", "id", 4), ("test", "id", 4),
                ("ood", "near_parameter", 3), ("ood", "geometry_shift", 2)]
        for split, category, n_designs in plan:
            for d in range(n_designs):
                if category == "geometry_shift":
                    params = {"radius": 0.05, "epsilon_real": 2.0}  # F5 space: no thickness
                else:
                    shift = 0.6 if category == "near_parameter" else 0.0
                    params = {"thickness": float(rng.uniform(0.1, 0.5) + shift),
                              "epsilon_real": float(rng.uniform(1.5, 4.0))}
                for wavelength in (0.8, 1.0, 1.2):
                    t = 0.5 + 0.4 * np.cos(4 * params.get("thickness", 0.3) * params["epsilon_real"] / wavelength)
                    group = samples.create_group(f"s{index:04d}")
                    index += 1
                    group.attrs["design_id"] = f"{category}_{split}_{d}"
                    group.attrs["split"] = split
                    group.attrs["ood_category"] = category
                    group.attrs["wavelength"] = wavelength
                    group.attrs["resolution"] = 0.025
                    group.attrs["design_params"] = json.dumps(params)
                    group.attrs["targets"] = json.dumps({"T": float(t), "R": float(1 - t), "probe": [1, 2]})


def check_loader_and_study(workdir: Path) -> None:
    from ai.datasets.neonbench import load_neonbench_dataset
    from ai.experiments.multiseed import run_study

    path = workdir / "F2_synthetic.h5"
    write_synthetic(path)
    dataset = load_neonbench_dataset(path)
    meta = dataset.metadata
    assert dataset.feature_columns == ["thickness", "epsilon_real", "wavelength"], dataset.feature_columns
    assert dataset.target_columns == ["T", "R"]
    assert meta["design_counts"] == {"train": 12, "val": 4, "test": 4, "ood_near_parameter": 3}, meta["design_counts"]
    assert meta["split_sizes"]["train"] == 36
    assert meta["skipped_samples"] == {"ood_geometry_shift": 6}, meta["skipped_samples"]
    assert meta["parameter_domain"]["thickness"] == {"min": 0.1, "max": 0.5}

    out = workdir / "study"
    summary = run_study({
        "output_directory": out.as_posix(),
        "datasets": [{"path": path.as_posix()}],
        "seeds": [0, 1],
        "train_design_budgets": [6, 0.5, "all", 999],
        "ensemble": {"members": 3},
        "model_config": {
            "mlp": {"training": {"epochs": 150, "early_stopping_patience": 30}},
            "gaussian_process": {"n_restarts": 0},
            "random_forest": {"n_estimators": 50},
        },
    })
    with (out / "runs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    models = {r["model"] for r in rows}
    assert models == {"ridge", "random_forest", "gaussian_process", "mlp", "mlp_ensemble3"}, models
    assert {r["split"] for r in rows} == {"test", "ood_near_parameter"}
    # budgets 6 and 0.5 both resolve to 6 of 12 designs; 999 exceeds the train set and is skipped.
    assert {r["budget"] for r in rows} == {"6", "0.5", "all"}, {r["budget"] for r in rows}
    assert len(rows) == 5 * 3 * 2 * 2, len(rows)
    assert summary["skipped_budgets"] == [{"family": "F2", "budget": 999, "reason": "exceeds 12 train designs"}]
    for row in rows:
        assert np.isfinite(float(row["mean_mae"])), row
        assert int(row["train_designs"]) == (12 if row["budget"] == "all" else 6), row
        assert int(row["train_samples"]) == 3 * int(row["train_designs"]), row
        has_spread = row["model"] in {"random_forest", "gaussian_process", "mlp_ensemble3"}
        assert np.isfinite(float(row["coverage_90"])) == has_spread, row
        assert np.isfinite(float(row["coverage_90_cal"])) == has_spread, row
    # Design-level resampling: at a sub-budget, seeds draw different designs, so even
    # the deterministic ridge differs across seeds; at "all" it cannot.
    ridge = {(r["budget"], r["seed"], r["split"]): float(r["mean_mae"]) for r in rows if r["model"] == "ridge"}
    assert ridge[("6", "0", "test")] != ridge[("6", "1", "test")], "sub-budget seeds drew identical designs"
    assert ridge[("all", "0", "test")] == ridge[("all", "1", "test")]
    with (out / "aggregated.csv").open() as handle:
        aggregated = list(csv.DictReader(handle))
    assert all(r["n_seeds"] == "2" for r in aggregated)
    assert summary["skipped_datasets"] == {}
    from ai.experiments.report import headline, load

    report_dir = workdir / "report"
    report_dir.mkdir()
    headline(load([out]), report_dir)
    text = (report_dir / "headline.md").read_text()
    assert "| F2 | test | 12 |" in text and "cov90" in text, text[:400]
    # Refuses to clobber a non-empty output directory unless told to.
    try:
        run_study({"output_directory": out.as_posix(), "datasets": [{"path": path.as_posix()}]})
    except FileExistsError:
        pass
    else:
        raise AssertionError("run_study overwrote a non-empty output directory")
    print(f"loader + multi-seed study OK ({len(rows)} runs)")


def main() -> None:
    check_requests()
    check_f6_gate()
    with tempfile.TemporaryDirectory() as tmp:
        check_loader_and_study(Path(tmp))
    print("study pipeline tests passed")


if __name__ == "__main__":
    main()
