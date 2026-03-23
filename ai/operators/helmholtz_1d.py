from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def discrete_centerline_residual_numpy(
    field: np.ndarray,
    epsilon_profile: np.ndarray,
    wavelengths: np.ndarray | float,
    dx: float,
) -> np.ndarray:
    field_values = np.asarray(field, dtype=np.float64)
    epsilon_values = np.asarray(epsilon_profile, dtype=np.float64)
    wavelength_values = np.asarray(wavelengths, dtype=np.float64)

    if field_values.ndim == 2:
        field_values = field_values[None, ...]
    if epsilon_values.ndim == 2:
        epsilon_values = epsilon_values[None, ...]
    if wavelength_values.ndim == 0:
        wavelength_values = np.asarray([float(wavelength_values)], dtype=np.float64)

    second_derivative = (field_values[:, 2:, :] - 2.0 * field_values[:, 1:-1, :] + field_values[:, :-2, :]) / (
        dx * dx
    )
    field_mid = field_values[:, 1:-1, :]
    epsilon_mid = epsilon_values[:, 1:-1, :]
    k0_sq = ((2.0 * math.pi / wavelength_values) ** 2).reshape(-1, 1)

    residual_real = second_derivative[:, :, 0] + k0_sq * (
        epsilon_mid[:, :, 0] * field_mid[:, :, 0] - epsilon_mid[:, :, 1] * field_mid[:, :, 1]
    )
    residual_imag = second_derivative[:, :, 1] + k0_sq * (
        epsilon_mid[:, :, 0] * field_mid[:, :, 1] + epsilon_mid[:, :, 1] * field_mid[:, :, 0]
    )
    return np.stack([residual_real, residual_imag], axis=-1)


def discrete_centerline_residual_torch(
    field: torch.Tensor,
    epsilon_profile: torch.Tensor,
    wavelengths: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    second_derivative = (field[:, 2:, :] - 2.0 * field[:, 1:-1, :] + field[:, :-2, :]) / (dx * dx)
    field_mid = field[:, 1:-1, :]
    epsilon_mid = epsilon_profile[:, 1:-1, :]
    k0_sq = ((2.0 * math.pi / wavelengths) ** 2).view(-1, 1)

    residual_real = second_derivative[:, :, 0] + k0_sq * (
        epsilon_mid[:, :, 0] * field_mid[:, :, 0] - epsilon_mid[:, :, 1] * field_mid[:, :, 1]
    )
    residual_imag = second_derivative[:, :, 1] + k0_sq * (
        epsilon_mid[:, :, 0] * field_mid[:, :, 1] + epsilon_mid[:, :, 1] * field_mid[:, :, 0]
    )
    return torch.stack([residual_real, residual_imag], dim=-1)


def residual_statistics_numpy(
    residual: np.ndarray,
    physics_mask: np.ndarray,
) -> dict[str, Any]:
    residual_values = np.asarray(residual, dtype=np.float64)
    mask_values = np.asarray(physics_mask, dtype=bool)
    if residual_values.ndim == 2:
        residual_values = residual_values[None, ...]
    if mask_values.ndim == 1:
        mask_values = mask_values[None, ...]

    mask_interior = mask_values[:, 1:-1]
    magnitude = np.sqrt(np.sum(residual_values**2, axis=-1))
    sample_mean: list[float] = []
    sample_max: list[float] = []
    for sample_index in range(magnitude.shape[0]):
        local_mask = mask_interior[sample_index]
        if not np.any(local_mask):
            sample_mean.append(0.0)
            sample_max.append(0.0)
            continue
        local_values = magnitude[sample_index][local_mask]
        sample_mean.append(float(np.mean(local_values)))
        sample_max.append(float(np.max(local_values)))

    return {
        "sample_mean": sample_mean,
        "sample_max": sample_max,
        "global_mean": float(np.mean(sample_mean)) if sample_mean else 0.0,
        "global_max": float(np.max(sample_max)) if sample_max else 0.0,
    }
