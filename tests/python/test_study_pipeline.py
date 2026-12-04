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
            _assert_hybrid_window(family, request)
            _assert_wavelength_isolated(family, request)
            # Full periodic ring sourced and monitored at every resolution.
            last = request["config"]["grid"]["ny"] - 2
            for section in ("source", "monitors"):
                block = request["config"][section]
                assert (block["y_min_index"], block["y_max_index"]) == (0, last), (
                    f"{family}/{request['ood_category']}: {section} rows do not cover the ring 0..{last}")
            if request["ood_category"] != "geometry_shift":
                assert request["solve_family"] == family
                continue
            source = request["ood_source_family"]
            assert source and source != family, f"{family}: geometry shift without a foreign source"
            assert request["solve_family"] == source
            assert "_source_family" not in request["params"]
    print("request building OK for", ", ".join(families()))


def check_shift_bands() -> None:
    """near_parameter shifts every continuous parameter 0-15% of its range outside
    the ID domain, far_parameter 15-50%, so the two splits are disjoint
    (regression: far drew 0-50% and contained the near band)."""
    from ai.benchmark.families import families
    from ai.benchmark.ood import sample_ood_designs

    for family, spec in families().items():
        for category, lo, hi in (("near_parameter", 0.0, 0.15), ("far_parameter", 0.15, 0.5)):
            for params in sample_ood_designs(family, category, 200, seed=7):
                for name, domain in spec.design_params.items():
                    if name == "m":
                        continue
                    width = domain.max_value - domain.min_value
                    value = params[name]
                    outside = max(domain.min_value - value, value - domain.max_value, 0.0) / width
                    assert lo - 1e-9 <= outside <= hi + 1e-9, (family, category, name, value, outside)
    print("near/far shift bands disjoint OK")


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


def _assert_hybrid_window(family: str, request: dict) -> None:
    """Model B/C windows must lie past the source and outside both PMLs on every
    F2/F3 sample solved under that family, and land on its grid points."""
    from ai.experiments.hybrid import WINDOWS, window_positions

    if family not in WINDOWS or request["solve_family"] != family:
        return
    config = request["config"]
    grid = config["grid"]
    dx = grid["dx"]
    cells = config["physics"]["absorbing_layer"]["pml"]["cells"]
    lo, hi = WINDOWS[family]
    where = f"{family}/{request['ood_category']}/{request['design_id']}"
    assert config["source"]["x_index"] * dx < lo, f"{where}: source inside the hybrid window"
    assert cells * dx < lo and hi < (grid["nx"] - 1 - cells) * dx, f"{where}: window overlaps the PML"
    steps = window_positions(family) / dx
    assert np.allclose(steps, np.round(steps), atol=1e-6), f"{where}: window not on the grid"


def _assert_wavelength_isolated(family: str, request: dict) -> None:
    """Only wavelength_shift may leave the ID wavelength grid (regression: every
    OOD category was also a wavelength extrapolation)."""
    from ai.benchmark.families import families, family_wavelengths

    grid = family_wavelengths(families()[request["solve_family"]], request["params"])
    inside = min(grid) - 1e-9 <= request["wavelength"] <= max(grid) + 1e-9
    assert inside == (request["ood_category"] != "wavelength_shift"), (
        f"{family}/{request['ood_category']}: wavelength {request['wavelength']} vs ID grid {grid}")
    assert request["config"]["geometry"] == {"averaging": "arithmetic"}


def check_geometry_consumers(workdir: Path) -> None:
    """Solve real F2/F3/F6 samples off the grid: the hybrid epsilon profile must
    equal the solver's map, the true field must satisfy the 1D residual, labels
    must follow nominal theory, and F6 absorption must balance."""
    import subprocess

    import torch

    from ai.benchmark.families import families
    from ai.benchmark.generate import _sample_request
    from ai.benchmark.targets import compute_targets
    from ai.benchmark.theory import nominal_transmission
    from ai.experiments.hybrid import BASE_DX, centerline_residual, epsilon_window, window_positions
    from ai.utils import load_json, write_json

    binary = Path(sys.argv[2]).resolve() / "neon_run"
    cases = {
        "F2": {"thickness": 0.2613, "epsilon_real": 2.7},
        "F3": {"thickness_hl": 0.3377, "epsilon_hl": 4.1, "thickness_l": 0.2291, "epsilon_l": 1.0},
        "F6": {"radius": 0.0333, "epsilon_real": 2.2, "epsilon_imag": 0.2},
    }
    for family, params in cases.items():
        spec = families()[family]
        run_dir = workdir / f"geom_{family}"
        request = _sample_request(
            family=family, spec=spec, base_config=load_json(spec.base_config_path), params=params, wavelength=0.9,
            design_id="t", split="t", ood_category="id", ood_source_family="", run_dir=run_dir)
        write_json(run_dir / "config.json", request["config"])
        subprocess.run([str(binary), "--config", str(run_dir / "config.json")], check=True, capture_output=True)
        targets = compute_targets(family, run_dir, 0.9, params, request["config"])
        if family == "F6":
            assert abs(targets["A_vol"] / targets["absorption_1tr"] - 1.0) < 0.02, targets
            continue
        theory = nominal_transmission(request["config"]["structures"], 0.9)
        assert abs(targets["T"] - theory["T"]) < 0.02, (family, targets["T"], theory)
        xs = window_positions(family)
        index = np.round(xs / BASE_DX).astype(int)
        load = lambda name: np.loadtxt(run_dir / f"{name}.csv", delimiter=",")[20, index]
        eps = epsilon_window(family, params, xs)
        assert np.allclose(eps[:, 0], load("epsilon_real"), atol=1e-9), f"{family}: hybrid eps != solver map"
        field = np.stack([load("field_real"), load("field_imag")], axis=-1)
        residual = centerline_residual(torch.as_tensor(field)[None], torch.as_tensor(eps)[None],
                                       torch.tensor([0.9], dtype=torch.float64), BASE_DX)
        scale = (2 * np.pi / 0.9) ** 2 * np.abs(field).max()
        assert float(residual.abs().max()) / scale < 1e-6, f"{family}: true field violates the 1D residual"
    print("geometry consumers OK (F2, F3, F6)")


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
            "mlp": {
                "training": {"epochs": 150, "early_stopping_patience": 30},
                "candidates": [{"model": {"hidden_sizes": [16]}}, {"model": {"hidden_sizes": [32, 32]}}],
            },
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
    # Tuning: the MLP records its chosen candidate and the ensemble reuses it.
    for row in rows:
        if row["model"] in {"mlp", "mlp_ensemble3"}:
            assert json.loads(row["selected"])["model"]["hidden_sizes"] in ([16], [32, 32]), row["selected"]
    for key in {(r["budget"], r["seed"]) for r in rows}:
        chosen = {r["selected"] for r in rows if (r["budget"], r["seed"]) == key and r["model"] in {"mlp", "mlp_ensemble3"}}
        assert len(chosen) == 1, f"ensemble did not reuse the tuned MLP config at {key}: {chosen}"
    # Calibration split is disjoint from the selection split, by design identity.
    from ai.experiments.multiseed import split_validation

    select, calibrate = split_validation(dataset.val, "val_half", seed=0)
    sel_designs = {r["design_id"] for r in select.rows}
    cal_designs = {r["design_id"] for r in calibrate.rows}
    assert sel_designs and cal_designs and not (sel_designs & cal_designs)
    assert sel_designs | cal_designs == {r["design_id"] for r in dataset.val.rows}
    # Paired comparisons: a model compared with itself has zero difference; Holm >= raw p.
    from ai.experiments.compare import bootstrap, compare, holm

    pairwise = compare(out, budget="all", pairs=[("gaussian_process", "ridge"), ("mlp", "mlp_ensemble3")], n_boot=500)
    assert {(r["model_a"], r["model_b"]) for r in pairwise} == {("gaussian_process", "ridge"), ("mlp", "mlp_ensemble3")}
    for r in pairwise:
        assert r["n_designs"] == (4 if r["split"] == "test" else 3) and r["n_seeds"] == 2, r
        assert r["ci95_lo"] <= r["delta_mae"] <= r["ci95_hi"] and r["p_holm"] >= r["p_boot"], r
        assert abs((r["mae_a"] - r["mae_b"]) - r["delta_mae"]) < 1e-12
    assert bootstrap(np.zeros(5), n_boot=200)[:2] == (0.0, 0.0)
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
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
    counted = run_study({
        "output_directory": (workdir / "counted").as_posix(), "datasets": [{"path": path.as_posix()}],
        "seeds": [0], "models": ["ridge"], "ensemble": {"members": 0},
        "train_design_budgets": [8, "all"], "budget_counts_validation": True})
    with (workdir / "counted" / "runs.csv").open() as handle:
        sizes = {(r["budget"], r["total_designs"], r["train_designs"]) for r in csv.DictReader(handle)}
    assert sizes == {("8", "8", "6"), ("all", "16", "12")} and counted["n_runs"] == 4, sizes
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
    check_shift_bands()
    check_f6_gate()
    with tempfile.TemporaryDirectory() as tmp:
        check_loader_and_study(Path(tmp))
        if len(sys.argv) > 2:
            check_geometry_consumers(Path(tmp))
    print("study pipeline tests passed")


if __name__ == "__main__":
    main()
