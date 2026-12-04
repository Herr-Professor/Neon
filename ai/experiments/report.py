"""Paper tables and figures from one or more multi-seed study directories.

Reads every ``aggregated.csv`` under the given study directories and writes, in
``--out``:
  headline.md / headline.csv   per family x split at the largest budget: MAE (95% CI),
                               90% coverage raw -> calibrated, for every model
  data_efficiency_<F>.png      MAE vs train designs (test and mean-over-OOD), per model
  calibration_<F>.png          90% interval coverage vs train designs, raw and
                               val-calibrated, for models with a predictive spread

Usage:
  PYTHONPATH=. .venv/bin/python -m ai.experiments.report --studies output/studies/neonbench_v1/* --out output/studies/neonbench_v1/report
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

# Fixed model -> categorical slot (dataviz reference palette, light mode; validated,
# contrast WARN relieved by per-model marker shapes + direct labels + the tables).
MODEL_STYLE = {
    "ridge": ("Ridge (poly)", "#2a78d6", "o"),
    "random_forest": ("Random forest", "#eb6834", "s"),
    "gaussian_process": ("Gaussian process", "#1baf7a", "^"),
    "mlp": ("MLP (Model A)", "#eda100", "D"),
    "mlp_ensemble5": ("MLP ensemble ×5", "#e87ba4", "v"),
    "hybrid_b": ("Hybrid B (field)", "#008300", "P"),
    "hybrid_c": ("Hybrid C (physics)", "#6250d6", "X"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"


def load(studies: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for study in studies:
        path = study / "aggregated.csv"
        if path.exists():
            with path.open() as handle:
                rows.extend(csv.DictReader(handle))
    return rows


def f(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return float("nan")


def largest_budget(rows: list[dict[str, str]], family: str) -> str:
    candidates = {r["budget"]: f(r, "total_designs_mean") for r in rows if r["family"] == family}
    return max(candidates, key=candidates.get)


def headline(rows: list[dict[str, str]], out: Path) -> None:
    families = sorted({r["family"] for r in rows})
    models = [m for m in MODEL_STYLE if any(r["model"] == m for r in rows)]
    table: list[dict[str, str]] = []
    lines = ["| Family | Split | Labelled designs | " + " | ".join(MODEL_STYLE[m][0] for m in models) + " |",
             "|" + "---|" * (3 + len(models))]
    for family in families:
        budget = largest_budget(rows, family)
        splits = sorted({r["split"] for r in rows if r["family"] == family}, key=lambda s: (s != "test", s))
        for split in splits:
            cells = []
            designs = ""
            for model in models:
                match = [r for r in rows if (r["family"], r["model"], r["budget"], r["split"]) == (family, model, budget, split)]
                if not match:
                    cells.append("—")
                    continue
                r = match[0]
                designs = f"{f(r, 'total_designs_mean'):.0f}"
                mae, hi = f(r, "mean_mae_mean"), f(r, "mean_mae_ci95_hi")
                text = f"{mae:.4f} ± {hi - mae:.4f}" if np.isfinite(hi) else f"{mae:.4f}"
                cov, cal = f(r, "coverage_90_mean"), f(r, "coverage_90_cal_mean")
                if np.isfinite(cov):
                    text += f"<br>cov90 {cov:.2f}→{cal:.2f}" if np.isfinite(cal) else f"<br>cov90 {cov:.2f}"
                cells.append(text)
                table.append({
                    "family": family, "split": split, "budget": budget, "train_designs": designs,
                    "model": model, "mae": f"{mae:.6f}", "mae_ci95_half": f"{hi - mae:.6f}",
                    "coverage_90": f"{cov:.4f}", "coverage_90_cal": f"{cal:.4f}",
                })
            lines.append(f"| {family} | {split.replace('ood_', 'OOD ')} | {designs} | " + " | ".join(cells) + " |")
    (out / "headline.md").write_text(
        "Mean MAE over targets ± 95% t-interval half-width across 5 seeds, at each family's largest "
        "training budget. cov90 = empirical coverage of the nominal 90% Gaussian interval, raw → "
        "after validation-set variance rescaling.\n\n" + "\n".join(lines) + "\n"
    )
    with (out / "headline.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def _style_axes(ax) -> None:
    ax.set_xscale("log", base=2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)


def _series(rows, family, model, split_filter, metric):
    by_budget: dict[float, list[float]] = defaultdict(list)
    for r in rows:
        if r["family"] == family and r["model"] == model and split_filter(r["split"]):
            value = f(r, f"{metric}_mean")
            if np.isfinite(value):
                by_budget[f(r, "total_designs_mean")].append(value)
    xs = sorted(by_budget)
    return np.asarray(xs), np.asarray([np.mean(by_budget[x]) for x in xs])


def _direct_label(ax, x, y, text, color) -> None:
    if len(x):
        ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
        ax.plot([], [], color=color)


def data_efficiency(rows, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for family in sorted({r["family"] for r in rows}):
        budgets = {f(r, "total_designs_mean") for r in rows if r["family"] == family}
        if len(budgets) < 3:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
        fig.patch.set_facecolor("#fcfcfb")
        panels = (("In-distribution test", lambda s: s == "test"),
                  ("Out-of-distribution (mean over categories)", lambda s: s.startswith("ood_")))
        for ax, (title, split_filter) in zip(axes, panels):
            ax.set_facecolor("#fcfcfb")
            for model, (label, color, marker) in MODEL_STYLE.items():
                x, y = _series(rows, family, model, split_filter, "mean_mae")
                if not len(x):
                    continue
                ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=label)
            ax.set_yscale("log")
            _style_axes(ax)
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlabel("Labelled designs (train + validation)", fontsize=9, color=INK)
        axes[0].set_ylabel("Mean MAE (log)", fontsize=9, color=INK)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"{family}: error vs training data", x=0.01, ha="left", y=1.08, fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(out / f"data_efficiency_{family}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def calibration(rows, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spread_models = ["random_forest", "gaussian_process", "mlp_ensemble5"]
    for family in sorted({r["family"] for r in rows}):
        budgets = {f(r, "total_designs_mean") for r in rows if r["family"] == family}
        if len(budgets) < 3:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        fig.patch.set_facecolor("#fcfcfb")
        panels = (("Raw predictive std", "coverage_90"), ("After validation rescaling", "coverage_90_cal"))
        for ax, (title, metric) in zip(axes, panels):
            ax.set_facecolor("#fcfcfb")
            ax.axhline(0.9, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate("nominal 0.90", (0, 0.9), xycoords=("axes fraction", "data"), xytext=(4, -11),
                        textcoords="offset points", ha="left", fontsize=8, color=MUTED)
            for model in spread_models:
                label, color, marker = MODEL_STYLE[model]
                for split_name, split_filter, style in (("ID", lambda s: s == "test", "-"),
                                                        ("OOD", lambda s: s.startswith("ood_"), (0, (2, 2)))):
                    x, y = _series(rows, family, model, split_filter, metric)
                    if not len(x):
                        continue
                    ax.plot(x, y, color=color, linewidth=2, linestyle=style, marker=marker, markersize=6,
                            markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=f"{label} ({split_name})")
            ax.set_ylim(0, 1.02)
            _style_axes(ax)
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlabel("Labelled designs (train + validation)", fontsize=9, color=INK)
        axes[0].set_ylabel("Empirical 90% coverage", fontsize=9, color=INK)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, 1.10))
        fig.suptitle(f"{family}: are the uncertainty intervals honest? (solid = ID test, dashed = OOD)",
                     x=0.01, ha="left", y=1.17, fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(out / f"calibration_{family}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and figures from multi-seed studies")
    parser.add_argument("--studies", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.studies)
    if not rows:
        raise SystemExit("no aggregated.csv found in the given study directories")
    headline(rows, args.out)
    data_efficiency(rows, args.out)
    calibration(rows, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
