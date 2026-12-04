"""Build every results table and figure of the NeonBench paper from the study outputs.

No number in paper/main.tex results tables is typed by hand: rerun this script after
any study rerun.

Inputs
  output/studies/neonbench_v02/{F2,F3,F5}_final/{aggregated,pairwise}.csv
  output/studies/neonbench_v02/report/*.png
  output/neonbench/<F>/label_audit_*.json, output/neonbench/qualification/qualification_matrix.csv
  output/neonbench/{F2,F3}/*_final.h5 (OOD label error against nominal theory)
Outputs
  paper/tables/*.tex, paper/figures/*.png, paper/tables/numbers.json

Usage: PYTHONPATH=. .venv/bin/python paper/figure_scripts/make_tables.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "output" / "studies" / "neonbench_v02"
DATA = ROOT / "output" / "neonbench"
TABLES = ROOT / "paper" / "tables"
FIGURES = ROOT / "paper" / "figures"
FAMILIES = ("F2", "F3", "F5")
SPLITS = ("test", "ood_near_parameter", "ood_far_parameter", "ood_material_shift",
          "ood_wavelength_shift", "ood_resolution_shift")
SPLIT_NAME = {"test": "ID test", "ood_near_parameter": "Near", "ood_far_parameter": "Far",
              "ood_material_shift": "Material", "ood_wavelength_shift": "Wavelength",
              "ood_resolution_shift": "Resolution"}
MODELS = ("ridge", "random_forest", "gaussian_process", "mlp", "mlp_ensemble5", "hybrid_b", "hybrid_c")
MODEL_NAME = {"ridge": "Ridge", "random_forest": "RF", "gaussian_process": "GP", "mlp": "MLP",
              "mlp_ensemble5": "Ens.", "hybrid_b": "B", "hybrid_c": "C"}
NUMBERS: dict = {}


def read(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def fnum(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return float("nan")


def milli(x: float) -> str:
    """MAE in units of 1e-3, three significant figures."""
    v = 1e3 * x
    if not np.isfinite(v):
        return "--"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def headline() -> None:
    lines = [r"\begin{tabular}{ll" + "r" * len(MODELS) + "}", r"\toprule",
             "Family & Split & " + " & ".join(MODEL_NAME[m] for m in MODELS) + r" \\", r"\midrule"]
    for family in FAMILIES:
        rows = {(r["model"], r["split"]): r for r in read(STUDIES / f"{family}_final" / "aggregated.csv")
                if r["budget"] == "all"}
        for i, split in enumerate(SPLITS):
            values = {m: fnum(rows[(m, split)]["mean_mae_mean"]) for m in MODELS if (m, split) in rows}
            best = min(values.values())
            cells = []
            for m in MODELS:
                if m not in values:
                    cells.append("--")
                    continue
                text = milli(values[m])
                cells.append(rf"\textbf{{{text}}}" if values[m] <= best * (1 + 1e-12) else text)
                NUMBERS.setdefault("mae_full", {}).setdefault(family, {}).setdefault(split, {})[m] = values[m]
            label = family if i == 0 else ""
            lines.append(f"{label} & {SPLIT_NAME[split]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if family != FAMILIES[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TABLES / "headline.tex").write_text("\n".join(lines) + "\n")


PAIRS = (("hybrid_b", "mlp"), ("hybrid_c", "mlp"), ("hybrid_b", "hybrid_c"),
         ("mlp", "mlp_ensemble5"), ("gaussian_process", "mlp_ensemble5"))
PAIR_NAME = {("hybrid_b", "mlp"): r"B $-$ MLP", ("hybrid_c", "mlp"): r"C $-$ MLP",
             ("hybrid_b", "hybrid_c"): r"B $-$ C", ("mlp", "mlp_ensemble5"): r"MLP $-$ Ens.",
             ("gaussian_process", "mlp_ensemble5"): r"GP $-$ Ens."}


def pairwise() -> None:
    for family in ("F2", "F3"):
        rows = {(r["model_a"], r["model_b"], r["split"]): r
                for r in read(STUDIES / f"{family}_final" / "pairwise.csv") if r["budget"] == "all"}
        lines = [r"\begin{tabular}{l" + "r" * len(PAIRS) + "}", r"\toprule",
                 "Split & " + " & ".join(PAIR_NAME[p] for p in PAIRS) + r" \\", r"\midrule"]
        for split in SPLITS:
            cells = []
            for a, b in PAIRS:
                r = rows[(a, b, split)]
                d, lo, hi, p = (fnum(r[k]) for k in ("delta_mae", "ci95_lo", "ci95_hi", "p_holm"))
                text = f"{1e3 * d:+.1f}"
                if p < 0.05:
                    text = rf"\textbf{{{text}}}"
                cells.append(rf"{text}\,{{\scriptsize[{1e3 * lo:+.1f}, {1e3 * hi:+.1f}]}}")
                NUMBERS.setdefault("pairs_full", {}).setdefault(family, {}).setdefault(split, {})[f"{a}-{b}"] = {
                    "delta": d, "lo": lo, "hi": hi, "p_holm": p}
            lines.append(f"{SPLIT_NAME[split]} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TABLES / f"pairs_{family}.tex").write_text("\n".join(lines) + "\n")


SPREAD = ("random_forest", "gaussian_process", "mlp_ensemble5")


def uncertainty() -> None:
    lines = [r"\begin{tabular}{ll" + "rrr" * len(SPREAD) + "}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{MODEL_NAME[m]}}}" for m in SPREAD) + r" \\",
             " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(SPREAD))),
             "Family & Split & " + " & ".join(["raw", "cal.", r"$\rho$"] * len(SPREAD)) + r" \\", r"\midrule"]
    for family in FAMILIES:
        rows = {(r["model"], r["split"]): r for r in read(STUDIES / f"{family}_final" / "aggregated.csv")
                if r["budget"] == "all"}
        for i, split in enumerate(SPLITS):
            cells = []
            for m in SPREAD:
                r = rows[(m, split)]
                raw, cal, rho = (fnum(r[k]) for k in ("coverage_90_mean", "coverage_90_cal_mean", "spearman_err_std_mean"))
                cells += [f"{raw:.2f}", f"{cal:.2f}", f"{rho:.2f}"]
                NUMBERS.setdefault("uncertainty_full", {}).setdefault(family, {}).setdefault(split, {})[m] = {
                    "cov90": raw, "cov90_cal": cal, "spearman": rho}
            label = family if i == 0 else ""
            lines.append(f"{label} & {SPLIT_NAME[split]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if family != FAMILIES[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TABLES / "uncertainty.tex").write_text("\n".join(lines) + "\n")


def gates() -> None:
    qual = read(DATA / "qualification" / "qualification_matrix.csv")

    def metric(family: str, row: str, key: str) -> str:
        for r in qual:
            if r["family"] == family and r["row"] == row:
                # The metric field itself contains commas, which csv splits into extra columns.
                text = ",".join([r["metric"], *(r.get(None) or [])])
                for part in text.replace(";", ",").split(","):
                    if part.startswith(key + "="):
                        return part.split("=", 1)[1]
        return ""

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Family & Audit set & Mean err./std & Max err. & Distinct maps & Conv. order (gate) & PML ratio \\",
             r"\midrule"]
    for family in ("F1", "F2", "F3", "F4", "F5", "F6"):
        audit_path = next(iter(sorted((DATA / family).glob("label_audit_final.json"))), None) \
            or next(iter(sorted((DATA / family).glob("label_audit_*.json"))), None)
        rel = mx = maps = "--"
        profile = "--"
        if audit_path:
            audit = json.loads(audit_path.read_text())
            profile = audit_path.stem.replace("label_audit_", "")
            labels = audit.get("labels", {})
            if labels:
                rel = f"{100 * max(v['relative'] for v in labels.values()):.2f}\\%"
                mx = f"{max(v['max_error'] for v in labels.values()):.2g}"
            maps = f"{audit['distinct_maps']}/{audit['designs']}" if audit.get("designs") else "--"
            NUMBERS.setdefault("audit", {})[family] = {"profile": profile, **{k: v for k, v in audit.items() if k != "dataset"}}
        order, gate = metric(family, "convergence", "ratio"), metric(family, "convergence", "gate")
        pml = metric(family, "pml", "ratio")
        lines.append(f"{family} & {profile} & {rel} & {mx} & {maps} & {order} ({gate}) & {pml} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "gates.tex").write_text("\n".join(lines) + "\n")
    NUMBERS["qualification"] = qual


def ood_label_error() -> None:
    import h5py

    from ai.benchmark.families import families
    from ai.benchmark.theory import nominal_transmission

    lines = [r"\begin{tabular}{l" + "r" * len(SPLITS) + "}", r"\toprule",
             "Family & " + " & ".join(SPLIT_NAME[s].replace("ID test", "ID") for s in SPLITS) + r" \\", r"\midrule"]
    category = {"test": "id", **{s: s.replace("ood_", "") for s in SPLITS if s != "test"}}
    for family in ("F2", "F3"):
        spec = families()[family]
        errors: dict[str, list[float]] = {}
        with h5py.File(DATA / family / f"{family}_final.h5", "r") as handle:
            for group in handle["samples"].values():
                if group.attrs["ood_source_family"] not in ("", family):
                    continue
                params = json.loads(group.attrs["design_params"])
                theory = nominal_transmission(spec.build_structures(params), float(group.attrs["wavelength"]))
                errors.setdefault(group.attrs["ood_category"], []).append(
                    abs(json.loads(group.attrs["targets"])["T"] - theory["T"]))
        cells = []
        for split in SPLITS:
            e = np.asarray(errors[category[split]])
            cells.append(f"{1e3 * e.mean():.1f} ({1e3 * e.max():.0f})")
            NUMBERS.setdefault("label_error_T", {}).setdefault(family, {})[split] = {"mean": float(e.mean()), "max": float(e.max()), "n": int(e.size)}
        lines.append(f"{family} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "label_error.tex").write_text("\n".join(lines) + "\n")


def figures() -> None:
    for name in [f"data_efficiency_{f}.png" for f in FAMILIES] + [f"calibration_{f}.png" for f in FAMILIES]:
        shutil.copy2(STUDIES / "report" / name, FIGURES / name)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    headline()
    pairwise()
    uncertainty()
    gates()
    ood_label_error()
    figures()
    (TABLES / "numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=float))
    print("wrote", sorted(p.name for p in TABLES.iterdir()), sorted(p.name for p in FIGURES.iterdir()))


if __name__ == "__main__":
    main()
