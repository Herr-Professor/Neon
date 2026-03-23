#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: plot_sweep.py <sweep-summary.csv>")
        return 1

    sweep_path = Path(sys.argv[1])
    wavelengths: list[float] = []
    transmission: list[float] = []
    reflection: list[float] = []
    peak_intensity: list[float] = []

    with sweep_path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            wavelengths.append(float(row["wavelength"]))
            transmission.append(float(row["transmission_proxy"]))
            reflection.append(float(row["reflection_proxy"]))
            peak_intensity.append(float(row["max_intensity"]))

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    axes[0].plot(wavelengths, transmission, marker="o", label="Transmission proxy")
    axes[0].plot(wavelengths, reflection, marker="s", label="Reflection proxy")
    axes[0].set_xlabel("Wavelength")
    axes[0].set_ylabel("Flux proxy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(wavelengths, peak_intensity, marker="^", color="tab:red")
    axes[1].set_xlabel("Wavelength")
    axes[1].set_ylabel("Peak intensity")
    axes[1].grid(True, alpha=0.3)

    figure_path = sweep_path.with_suffix(".png")
    fig.savefig(figure_path, dpi=180)
    print(f"Wrote {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

