#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: plot_field.py <output-directory>")
        return 1

    output_dir = Path(sys.argv[1])
    intensity = read_matrix(output_dir / "intensity.csv")
    field_real = read_matrix(output_dir / "field_real.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(intensity, origin="lower", aspect="auto", cmap="magma")
    axes[0].set_title("Field intensity")
    axes[0].set_xlabel("x index")
    axes[0].set_ylabel("y index")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(field_real, origin="lower", aspect="auto", cmap="RdBu_r")
    axes[1].set_title("Real(E)")
    axes[1].set_xlabel("x index")
    axes[1].set_ylabel("y index")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    figure_path = output_dir / "field_plots.png"
    fig.savefig(figure_path, dpi=180)
    print(f"Wrote {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

