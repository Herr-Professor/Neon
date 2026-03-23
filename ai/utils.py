from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def repo_root_from_path(path: Path) -> Path:
    return path.resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def ensure_directory(path: Path, *, overwrite: bool = False) -> None:
    if overwrite and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def resolve_repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (repo_root / path)


def read_summary_csv(path: Path) -> dict[str, float]:
    with path.open() as handle:
        reader = csv.DictReader(handle)
        return {row["metric"]: float(row["value"]) for row in reader}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_line_samples_csv(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv_rows(path)
    columns = ["position", "real", "imag", "intensity", "phase", "forward_flux", "backward_flux"]
    return {
        column: np.asarray([float(row[column]) for row in rows], dtype=np.float64)
        for column in columns
    }


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_neon(binary: Path, config_path: Path) -> None:
    subprocess.run([str(binary), "--config", str(config_path)], check=True)


def format_float_tag(value: float) -> str:
    tag = f"{value:.6f}"
    return tag.replace(".", "_").replace("-", "m")


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if abs(denominator) > 1.0e-20 else 0.0


def geometric_mean(values: list[float]) -> float:
    logs = [math.log(max(value, 1.0e-20)) for value in values]
    return math.exp(sum(logs) / max(len(logs), 1))
