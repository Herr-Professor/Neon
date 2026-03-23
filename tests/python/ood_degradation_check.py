"""Run OOD dielectric slab solves and compare surrogate error growth outside the training domain.

Needs:
- output/ai/slab_family_dataset/dataset_metadata.json
- output/ai/slab_surrogate/best_checkpoint.pt or best_model.pt
- output/ai/slab_surrogate_eval/metrics_test.json
- examples/configs/case_b_dielectric_slab.json
- A built Neon binary at ./build/neon_run by default

Produces:
- output/validation/ood_degradation_summary.csv
- output/validation/ood_degradation_plot.png
"""

from pathlib import Path
import argparse
import csv
import json
import os
import subprocess

import numpy as np
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fail(message: str, code: int = 1) -> None:
    print(f"ERROR: {message}")
    raise SystemExit(code)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_summary_csv(path: Path) -> dict[str, float]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["metric"]: float(row["value"]) for row in reader}


def format_tag(value: float) -> str:
    return f"{value:.6f}".replace(".", "_").replace("-", "m")


def build_hidden_sizes(model_config: dict) -> list[int]:
    if "hidden_sizes" in model_config:
        return [int(value) for value in model_config["hidden_sizes"]]
    width = int(model_config.get("width", 64))
    depth = int(model_config.get("depth", 2))
    return [width] * depth


def activation_layer(name: str) -> type[torch.nn.Module]:
    normalized = name.lower()
    if normalized == "relu":
        return torch.nn.ReLU
    if normalized == "tanh":
        return torch.nn.Tanh
    if normalized == "gelu":
        return torch.nn.GELU
    fail(f"Unsupported surrogate activation '{name}'.")
    return torch.nn.ReLU


class MLPRegressor(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_sizes: list[int], activation: str, dropout: float) -> None:
        super().__init__()
        activation_cls = activation_layer(activation)
        layer_sizes = [input_dim] + hidden_sizes + [output_dim]
        layers: list[torch.nn.Module] = []
        for index in range(len(layer_sizes) - 2):
            layers.append(torch.nn.Linear(layer_sizes[index], layer_sizes[index + 1]))
            layers.append(activation_cls())
            if dropout > 0.0:
                layers.append(torch.nn.Dropout(dropout))
        layers.append(torch.nn.Linear(layer_sizes[-2], layer_sizes[-1]))
        self.network = torch.nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def load_surrogate_checkpoint(root: Path) -> dict:
    candidates = [
        root / "output/ai/slab_surrogate/best_model.pt",
        root / "output/ai/slab_surrogate/best_checkpoint.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            checkpoint = torch.load(candidate, map_location="cpu")
            checkpoint["_loaded_from"] = candidate.relative_to(root).as_posix()
            return checkpoint

    fail(
        "Missing output/ai/slab_surrogate/best_model.pt and output/ai/slab_surrogate/best_checkpoint.pt. "
        "Run the slab surrogate training workflow first."
    )
    return {}


def predict_surrogate(checkpoint: dict, features: np.ndarray) -> np.ndarray:
    model_config = checkpoint["model_config"]
    model = MLPRegressor(
        input_dim=int(checkpoint["input_dim"]),
        output_dim=int(checkpoint["output_dim"]),
        hidden_sizes=build_hidden_sizes(model_config),
        activation=str(model_config.get("activation", "relu")),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    feature_mean = np.asarray(checkpoint["feature_scaler"]["mean"], dtype=np.float64)
    feature_scale = np.asarray(checkpoint["feature_scaler"]["scale"], dtype=np.float64)
    feature_scale = np.where(feature_scale < 1.0e-12, 1.0, feature_scale)
    target_mean = np.asarray(checkpoint["target_scaler"]["mean"], dtype=np.float64)
    target_scale = np.asarray(checkpoint["target_scaler"]["scale"], dtype=np.float64)
    target_scale = np.where(target_scale < 1.0e-12, 1.0, target_scale)

    normalized = (features - feature_mean) / feature_scale
    with torch.no_grad():
        prediction_normalized = model(torch.as_tensor(normalized, dtype=torch.float32)).cpu().numpy()
    return prediction_normalized * target_scale + target_mean


def choose_wavelength_values(parameter_domain: dict) -> np.ndarray:
    wavelength_domain = parameter_domain["wavelength"]
    if "values" in wavelength_domain and len(wavelength_domain["values"]) >= 4:
        available = np.asarray(wavelength_domain["values"], dtype=np.float64)
        selected_indices = np.unique(np.round(np.linspace(0, len(available) - 1, 4)).astype(int))
        if selected_indices.shape[0] < 4:
            fail("Could not select four distinct in-domain wavelengths from dataset_metadata.json.")
        return available[selected_indices]
    return np.linspace(float(wavelength_domain["min"]), float(wavelength_domain["max"]), 4)


def choose_ood_axis_values(min_value: float, max_value: float, lower_floor: float) -> np.ndarray:
    span = max_value - min_value
    lower_start = max(lower_floor, min_value * 0.7)
    lower_stop = max(lower_start, min_value - 0.05 * span)
    if lower_stop >= min_value:
        lower_stop = max(lower_floor, min_value * 0.95)
    upper_start = max_value + 0.05 * span
    upper_stop = max_value * 1.3
    if upper_stop <= upper_start:
        upper_stop = max_value + 0.3 * span
    lower_values = np.linspace(lower_start, lower_stop, 2)
    upper_values = np.linspace(upper_start, upper_stop, 2)
    values = np.concatenate([lower_values, upper_values])
    return np.asarray(values, dtype=np.float64)


def build_case_config(base_case: dict, output_directory: Path, name: str, wavelength: float, thickness: float | None, eps_real: float | None) -> dict:
    payload = json.loads(json.dumps(base_case))
    payload["simulation"]["name"] = name
    payload["simulation"]["output_directory"] = output_directory.as_posix()
    payload["simulation"]["verbose"] = False
    payload["simulation"]["write_vtk"] = False
    payload["physics"]["wavelength"] = float(wavelength)
    payload["sweep"] = {"enabled": False, "wavelengths": []}
    if thickness is None or eps_real is None:
        payload["structures"] = []
    else:
        structure = payload["structures"][0]
        structure["size"][0] = float(thickness)
        permittivity = structure.get("permittivity", 1.0)
        if isinstance(permittivity, dict):
            structure["permittivity"]["real"] = float(eps_real)
            structure["permittivity"]["imag"] = float(structure["permittivity"].get("imag", 0.0))
        else:
            structure["permittivity"] = {"real": float(eps_real), "imag": 0.0}
    return payload


def run_neon(binary: Path, config_path: Path) -> None:
    completed = subprocess.run(
        [str(binary), "--config", str(config_path)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "unknown solver error"
        fail(f"Neon run failed for {config_path}: {message}")


def distance_from_domain_boundary(features: np.ndarray, minima: np.ndarray, maxima: np.ndarray) -> np.ndarray:
    spans = np.maximum(maxima - minima, 1.0e-12)
    lower = np.maximum(minima - features, 0.0)
    upper = np.maximum(features - maxima, 0.0)
    excess = (lower + upper) / spans
    return np.sqrt(np.sum(excess**2, axis=1))


def write_summary_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "thickness",
        "eps_real",
        "wavelength",
        "true_T",
        "pred_T",
        "true_R",
        "pred_R",
        "true_I",
        "pred_I",
        "err_T",
        "err_R",
        "err_I",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_plot(path: Path, distance: np.ndarray, err_t: np.ndarray, err_r: np.ndarray, err_i: np.ndarray, reference_metrics: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    plots = [
        ("Transmission", err_t, float(reference_metrics["per_target"]["normalized_transmission"]["mae"])),
        ("Reflection", err_r, float(reference_metrics["per_target"]["normalized_reflection"]["mae"])),
        ("Peak intensity", err_i, float(reference_metrics["per_target"]["normalized_peak_intensity"]["mae"])),
    ]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for axis, (label, values, reference), color in zip(axes, plots, colors):
        axis.scatter(distance, values, color=color, alpha=0.85, edgecolors="black", linewidths=0.3)
        axis.axhline(reference, linestyle="--", color="black", linewidth=1.0, label="In-domain test MAE")
        axis.set_xlabel("Distance beyond training boundary")
        axis.set_ylabel("Absolute error")
        axis.set_title(label)
        axis.grid(alpha=0.25)
        axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe surrogate degradation outside the slab-family training domain.")
    parser.add_argument("--build-dir", type=str, default="./build", help="Directory containing the Neon build outputs.")
    args = parser.parse_args()

    root = repo_root()
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = root / build_dir
    binary = build_dir / "neon_run"
    if not binary.exists():
        fail(f"Missing Neon binary at {binary}. Build the project first with cmake --build {build_dir}.")

    metadata_path = root / "output/ai/slab_family_dataset/dataset_metadata.json"
    metrics_path = root / "output/ai/slab_surrogate_eval/metrics_test.json"
    base_case_path = root / "examples/configs/case_b_dielectric_slab.json"
    missing = [path for path in [metadata_path, metrics_path, base_case_path] if not path.exists()]
    if missing:
        fail(
            "Missing OOD degradation inputs: "
            + ", ".join(path.relative_to(root).as_posix() for path in missing)
            + ". Run the dataset generation, surrogate training, and surrogate evaluation workflows first."
        )

    metadata = load_json(metadata_path)
    metrics_test = load_json(metrics_path)
    base_case = load_json(base_case_path)
    checkpoint = load_surrogate_checkpoint(root)

    parameter_domain = metadata["parameter_domain"]
    thickness_min = float(parameter_domain["thickness"]["min"])
    thickness_max = float(parameter_domain["thickness"]["max"])
    eps_min = float(parameter_domain["epsilon_real"]["min"])
    eps_max = float(parameter_domain["epsilon_real"]["max"])
    wavelength_values = choose_wavelength_values(parameter_domain)

    thickness_values = choose_ood_axis_values(
        thickness_min,
        thickness_max,
        lower_floor=0.05 * float(np.min(wavelength_values)) + 1.0e-6,
    )
    eps_values = choose_ood_axis_values(eps_min, eps_max, lower_floor=1.0)

    scratch_dir = root / "tmp/ood_configs"
    config_dir = scratch_dir / "generated"
    output_dir = scratch_dir / "runs"
    ensure_directory(config_dir)
    ensure_directory(output_dir)

    reference_summary_by_wavelength: dict[float, dict[str, float]] = {}
    for wavelength in wavelength_values:
        tag = format_tag(float(wavelength))
        case_output_dir = output_dir / f"reference_lambda_{tag}"
        config_path = config_dir / f"reference_lambda_{tag}.json"
        config_payload = build_case_config(
            base_case=base_case,
            output_directory=case_output_dir,
            name=f"ood_reference_lambda_{tag}",
            wavelength=float(wavelength),
            thickness=None,
            eps_real=None,
        )
        write_json(config_path, config_payload)
        run_neon(binary, config_path)
        summary_path = case_output_dir / "summary.csv"
        if not summary_path.exists():
            fail(f"Reference run for wavelength {wavelength:.6f} did not produce {summary_path}.")
        reference_summary_by_wavelength[round(float(wavelength), 12)] = read_summary_csv(summary_path)

    feature_rows: list[list[float]] = []
    summary_rows: list[dict[str, float]] = []
    case_counter = 0
    for thickness in thickness_values:
        for eps_real in eps_values:
            for wavelength in wavelength_values:
                case_tag = f"ood_{case_counter:03d}_lambda_{format_tag(float(wavelength))}"
                case_output_dir = output_dir / case_tag
                config_path = config_dir / f"{case_tag}.json"
                config_payload = build_case_config(
                    base_case=base_case,
                    output_directory=case_output_dir,
                    name=case_tag,
                    wavelength=float(wavelength),
                    thickness=float(thickness),
                    eps_real=float(eps_real),
                )
                write_json(config_path, config_payload)
                run_neon(binary, config_path)
                summary_path = case_output_dir / "summary.csv"
                if not summary_path.exists():
                    fail(f"OOD run {case_tag} did not produce {summary_path}.")

                slab_summary = read_summary_csv(summary_path)
                reference = reference_summary_by_wavelength[round(float(wavelength), 12)]
                true_t = slab_summary["transmission_proxy"] / reference["transmission_proxy"]
                true_r = slab_summary["reflection_proxy"] / reference["transmission_proxy"]
                true_i = slab_summary["max_intensity"] / reference["max_intensity"]

                feature_rows.append([float(thickness), float(eps_real), float(wavelength)])
                summary_rows.append(
                    {
                        "thickness": float(thickness),
                        "eps_real": float(eps_real),
                        "wavelength": float(wavelength),
                        "true_T": float(true_t),
                        "true_R": float(true_r),
                        "true_I": float(true_i),
                    }
                )
                case_counter += 1

    features = np.asarray(feature_rows, dtype=np.float64)
    predictions = predict_surrogate(checkpoint, features)
    if predictions.shape != (features.shape[0], 3):
        fail(f"Expected surrogate predictions with shape {(features.shape[0], 3)}, got {predictions.shape}.")

    for index, row in enumerate(summary_rows):
        row["pred_T"] = float(predictions[index, 0])
        row["pred_R"] = float(predictions[index, 1])
        row["pred_I"] = float(predictions[index, 2])
        row["err_T"] = abs(row["pred_T"] - row["true_T"])
        row["err_R"] = abs(row["pred_R"] - row["true_R"])
        row["err_I"] = abs(row["pred_I"] - row["true_I"])

    err_t = np.asarray([row["err_T"] for row in summary_rows], dtype=np.float64)
    err_r = np.asarray([row["err_R"] for row in summary_rows], dtype=np.float64)
    err_i = np.asarray([row["err_I"] for row in summary_rows], dtype=np.float64)

    ood_mae_by_target = {
        "normalized_transmission": float(np.mean(err_t)),
        "normalized_reflection": float(np.mean(err_r)),
        "normalized_peak_intensity": float(np.mean(err_i)),
    }
    ood_mean_mae = float(np.mean(list(ood_mae_by_target.values())))
    in_domain_mean_mae = float(metrics_test["overall"]["mean_mae"])
    degradation_ratio = ood_mean_mae / max(in_domain_mean_mae, 1.0e-12)

    if degradation_ratio < 2.0:
        verdict = "MILD DEGRADATION"
    elif degradation_ratio <= 5.0:
        verdict = "MODERATE DEGRADATION"
    else:
        verdict = "SEVERE DEGRADATION"

    boundary_distance = distance_from_domain_boundary(
        features,
        minima=np.asarray([thickness_min, eps_min, float(parameter_domain["wavelength"]["min"])], dtype=np.float64),
        maxima=np.asarray([thickness_max, eps_max, float(parameter_domain["wavelength"]["max"])], dtype=np.float64),
    )

    validation_dir = root / "output/validation"
    csv_path = validation_dir / "ood_degradation_summary.csv"
    plot_path = validation_dir / "ood_degradation_plot.png"
    write_summary_csv(csv_path, summary_rows)
    make_plot(plot_path, boundary_distance, err_t, err_r, err_i, metrics_test)

    print("OOD surrogate degradation summary")
    print(f"  Surrogate checkpoint: {checkpoint['_loaded_from']}")
    print("  Target                         In-domain test MAE   OOD MAE")
    print(
        "  normalized_transmission       "
        f"{metrics_test['per_target']['normalized_transmission']['mae']:.6f}           {ood_mae_by_target['normalized_transmission']:.6f}"
    )
    print(
        "  normalized_reflection         "
        f"{metrics_test['per_target']['normalized_reflection']['mae']:.6f}           {ood_mae_by_target['normalized_reflection']:.6f}"
    )
    print(
        "  normalized_peak_intensity     "
        f"{metrics_test['per_target']['normalized_peak_intensity']['mae']:.6f}           {ood_mae_by_target['normalized_peak_intensity']:.6f}"
    )
    print(f"  Overall mean MAE              {in_domain_mean_mae:.6f}           {ood_mean_mae:.6f}")
    print(f"  Verdict: {verdict}")
    print("  Note: OOD degradation is expected behavior, not a bug. Direct solver reevaluation remains mandatory.")
    print(f"  Summary CSV: {csv_path.relative_to(root).as_posix()}")
    print(f"  Plot: {plot_path.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
