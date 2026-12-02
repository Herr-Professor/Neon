"""Models B and C on NeonBench centerline families (F2, F3).

Model B (field-supervised hybrid): shared encoder -> scalar head (T, R) plus a
field head that predicts the complex centerline field E(x) on a fixed window.
Model C (physics-regularized hybrid): B plus the discrete 1D Helmholtz residual
  E'' + k0^2 eps(x) E = 0
of the *predicted* field on the window, with eps(x) built from the design
exactly as the solver rasterizes it.

The window is common to every sample of a family (ID and OOD) and lies in
homogeneous-source-free, PML-free territory for all of them (checked at import
by ``tests/python/test_study_pipeline.py``):
  F2: x in [0.700, 1.225]   (sources <= 0.675, right PML >= 1.25)
  F3: x in [0.625, 3.375]   (sources <= 0.600, PMLs <= 0.6 / >= 3.4)
F2/F3 use periodic-y full-height normal incidence, so the field is y-uniform and
the 1D residual of the *true* field vanishes up to round-off on the base grid —
which makes C's physics term exact rather than a proxy.

Only scalar predictions are scored by the study harness (same metrics as every
other model); field accuracy is reported in the fit info.
"""

from __future__ import annotations

import copy
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ai.datasets.tabular import SplitArray, fit_standard_scaler
from ai.field_models.centerline import HybridCenterlineNet

WINDOWS = {"F2": (0.700, 1.225), "F3": (0.625, 3.375)}
BASE_DX = 0.025


def window_positions(family: str) -> np.ndarray:
    lo, hi = WINDOWS[family]
    n = int(round((hi - lo) / BASE_DX)) + 1
    return lo + BASE_DX * np.arange(n)


@lru_cache(maxsize=8)
def _load_windows(dataset_path: str, family: str) -> dict[str, np.ndarray]:
    """sample_id -> (n_window, 2) [real, imag] centerline field on the window."""
    import json

    import h5py

    xs = window_positions(family)
    fields: dict[str, np.ndarray] = {}
    with h5py.File(dataset_path, "r") as handle:
        for sample_id, group in handle["samples"].items():
            if "centerline" not in group:
                continue
            columns = json.loads(group.attrs["centerline_columns"])
            data = group["centerline"][...]
            position = data[:, columns.index("position")]
            index = np.searchsorted(position, xs - 1e-9)
            index = np.clip(index, 0, len(position) - 1)
            if not np.allclose(position[index], xs, atol=1e-7):
                continue  # window not on this sample's grid (e.g. foreign geometry)
            fields[sample_id] = np.stack(
                [data[index, columns.index("real")], data[index, columns.index("imag")]], axis=-1
            )
    return fields


def epsilon_window(family: str, params: dict[str, float], xs: np.ndarray) -> np.ndarray:
    """(n, 2) [eps_real, eps_imag]: cell-averaged along x like the solver's
    arithmetic geometry averaging (F2/F3 structures span the full height)."""
    from ai.benchmark.families import families
    from ai.benchmark.theory import nominal_layers

    structures = families()[family].build_structures(params)
    x0 = min(s["center"][0] - 0.5 * s["size"][0] for s in structures)
    eps = np.zeros((xs.size, 2))
    eps[:, 0] = 1.0
    lo, hi = xs - 0.5 * BASE_DX, xs + 0.5 * BASE_DX
    for value, thickness in nominal_layers(structures):
        x1 = x0 + thickness
        fraction = np.clip(np.minimum(hi, x1) - np.maximum(lo, x0), 0.0, None) / BASE_DX
        eps[:, 0] += fraction * (value.real - 1.0)
        eps[:, 1] += fraction * value.imag
        x0 = x1
    return eps


def centerline_residual(field: torch.Tensor, eps: torch.Tensor, wavelengths: torch.Tensor, dx: float) -> torch.Tensor:
    """Discrete 1D Helmholtz residual on interior window points: (B, n-2, 2)."""
    second = (field[:, 2:] - 2.0 * field[:, 1:-1] + field[:, :-2]) / (dx * dx)
    k0_sq = ((2.0 * math.pi / wavelengths) ** 2).view(-1, 1)
    f, e = field[:, 1:-1], eps[:, 1:-1]
    real = second[..., 0] + k0_sq * (e[..., 0] * f[..., 0] - e[..., 1] * f[..., 1])
    imag = second[..., 1] + k0_sq * (e[..., 0] * f[..., 1] + e[..., 1] * f[..., 0])
    return torch.stack([real, imag], dim=-1)


def supports(family: str) -> bool:
    return family in WINDOWS


def _arrays(split: SplitArray, family: str, dataset_path: str):
    windows = _load_windows(dataset_path, family)
    xs = window_positions(family)
    keep = [i for i, r in enumerate(split.rows) if r["sample_id"] in windows]
    fields = np.stack([windows[split.rows[i]["sample_id"]] for i in keep]) if keep else np.zeros((0, xs.size, 2))
    eps = np.stack([epsilon_window(family, split.rows[i], xs) for i in keep]) if keep else np.zeros((0, xs.size, 2))
    wavelengths = np.asarray([split.rows[i]["wavelength"] for i in keep], dtype=float)
    return keep, fields, eps, wavelengths


def fit_hybrid(train: SplitArray, val: SplitArray, *, seed: int, config: dict[str, Any]):
    """Returns (predict, info). config: family, dataset_path, feature_columns,
    variant ("B" | "C"), optional candidates (weight overrides selected on val)."""
    candidates = config.get("candidates") or [{}]
    best = None
    trials = []
    for index, override in enumerate(candidates):
        merged = copy.deepcopy(config)
        merged.update(override)
        predict, info = _fit_one(train, val, seed=seed, config=merged)
        trials.append({"candidate": index, "val_scalar_mse_scaled": info["val_scalar_mse_scaled"]})
        if best is None or info["val_scalar_mse_scaled"] < best[1]["val_scalar_mse_scaled"]:
            best = (predict, info, index, override)
    predict, info, index, override = best
    info.update({"selected": override or None, "selected_index": index, "tuning_trials": trials})
    return predict, info


def _fit_one(train: SplitArray, val: SplitArray, *, seed: int, config: dict[str, Any]):
    family = config["family"]
    variant = config.get("variant", "B")
    field_weight = float(config.get("field_weight", 1.0))
    physics_weight = float(config.get("physics_weight", 0.0 if variant == "B" else 0.1))
    training = config.get("training", {})
    torch.manual_seed(seed)
    np.random.seed(seed)

    wavelength_index = list(config["feature_columns"]).index("wavelength")
    x_scaler = fit_standard_scaler(train.features)
    y_scaler = fit_standard_scaler(train.targets)
    keep_tr, field_tr, eps_tr, lam_tr = _arrays(train, family, config["dataset_path"])
    keep_va, field_va, eps_va, lam_va = _arrays(val if val.features.shape[0] else train, family, config["dataset_path"])
    val_split = val if val.features.shape[0] else train
    field_scale = float(np.std(field_tr)) if field_tr.size else 1.0

    def tensors(split, keep, field, eps, lam):
        return (
            torch.as_tensor(x_scaler.transform(split.features[keep]), dtype=torch.float32),
            torch.as_tensor(split.features[keep], dtype=torch.float32),
            torch.as_tensor(y_scaler.transform(split.targets[keep]), dtype=torch.float32),
            torch.as_tensor(field / field_scale, dtype=torch.float32),
            torch.as_tensor(eps, dtype=torch.float32),
            torch.as_tensor(lam, dtype=torch.float32),
        )

    tr = tensors(train, keep_tr, field_tr, eps_tr, lam_tr)
    va = tensors(val_split, keep_va, field_va, eps_va, lam_va)
    xs_t = torch.as_tensor(window_positions(family), dtype=torch.float32)
    model = HybridCenterlineNet(
        feature_dim=train.features.shape[1], scalar_output_dim=train.targets.shape[1],
        latent_dim=int(config.get("latent_dim", 64)),
        encoder_hidden_sizes=list(config.get("encoder_hidden_sizes", [64, 64])),
        scalar_hidden_sizes=list(config.get("scalar_hidden_sizes", [64])),
        field_hidden_sizes=list(config.get("field_hidden_sizes", [128, 128])),
        wavelength_index=wavelength_index, x_min=float(xs_t[0]), x_max=float(xs_t[-1]),
        activation=str(config.get("activation", "tanh")),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training.get("learning_rate", 1e-3)))
    mse = nn.MSELoss()
    batch_size = min(int(training.get("batch_size", 64)), len(tr[0]))
    generator = torch.Generator().manual_seed(seed)

    def losses(batch):
        xn, xr, y, field, eps, lam = batch
        out = model(xn, xr, xs_t, eps)
        scalar = mse(out["scalar"], y)
        field_loss = mse(out["field"], field)
        physics = torch.zeros(())
        if physics_weight > 0.0:
            residual = centerline_residual(out["field"], eps, lam, BASE_DX)
            k0_sq = ((2.0 * math.pi / lam) ** 2).view(-1, 1, 1)
            physics = torch.mean((residual / k0_sq) ** 2)
        return scalar, field_loss, physics

    best_val, best_epoch, stale = float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    patience = int(training.get("early_stopping_patience", 100))
    epochs = int(training.get("epochs", 1000))
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tr[0]), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            scalar, field_loss, physics = losses(tuple(t[idx] for t in tr))
            optimizer.zero_grad()
            (scalar + field_weight * field_loss + physics_weight * physics).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_scalar = float(losses(va)[0])
        if val_scalar < best_val - 1e-8:
            best_val, best_epoch, stale = val_scalar, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, val_field, val_physics = losses(va)
        pred_field = model(va[0], va[1], xs_t, va[4])["field"].numpy()
    ref = va[3].numpy()
    field_rel_l2 = float(np.linalg.norm(pred_field - ref) / max(np.linalg.norm(ref), 1e-12))

    def predict(features: np.ndarray):
        with torch.no_grad():
            scaled = model.predict_scalars(torch.as_tensor(x_scaler.transform(features), dtype=torch.float32))
        return y_scaler.inverse_transform(scaled.numpy().astype(np.float64)), None

    info = {
        "variant": variant, "field_weight": field_weight, "physics_weight": physics_weight,
        "best_epoch": best_epoch, "epochs_run": epoch, "val_scalar_mse_scaled": best_val,
        "val_field_rel_l2": field_rel_l2, "val_physics_residual": float(val_physics),
        "train_samples_with_field": len(keep_tr),
    }
    return predict, info
