from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ai.operators.helmholtz_1d import discrete_centerline_residual_torch


def helmholtz_residual_loss(
    *,
    predicted_field: torch.Tensor,
    epsilon_profile: torch.Tensor,
    wavelengths: torch.Tensor,
    physics_mask: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    residual = discrete_centerline_residual_torch(predicted_field, epsilon_profile, wavelengths, dx)
    mask = physics_mask[:, 1:-1]
    if mask.numel() == 0 or not torch.any(mask):
        return torch.zeros((), dtype=predicted_field.dtype, device=predicted_field.device)

    residual_energy = torch.sum(residual**2, dim=-1)
    masked_energy = residual_energy * mask.to(residual_energy.dtype)
    return masked_energy.sum() / torch.clamp(mask.sum(), min=1).to(residual_energy.dtype)


def boundary_wave_loss(
    *,
    predicted_field: torch.Tensor,
    wavelengths: torch.Tensor,
    boundary_mask: torch.Tensor,
    background_epsilon: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    forward, backward = forward_backward_components_torch(
        field=predicted_field,
        wavelengths=wavelengths,
        background_epsilon=background_epsilon,
        dx=dx,
    )
    mask = boundary_mask.to(torch.bool)
    if mask.numel() == 0 or not torch.any(mask):
        return torch.zeros((), dtype=predicted_field.dtype, device=predicted_field.device)

    mask_values = mask.to(predicted_field.dtype)
    backward_energy = torch.abs(backward) ** 2
    total_energy = torch.abs(forward) ** 2 + torch.abs(backward) ** 2
    numerator = (backward_energy * mask_values).sum(dim=1)
    denominator = (total_energy * mask_values).sum(dim=1).clamp_min(1.0e-12)
    valid = torch.any(mask, dim=1)
    if not torch.any(valid):
        return torch.zeros((), dtype=predicted_field.dtype, device=predicted_field.device)
    return (numerator[valid] / denominator[valid]).mean().to(predicted_field.dtype)


def source_consistency_loss(
    *,
    predicted_field: torch.Tensor,
    wavelengths: torch.Tensor,
    source_mask: torch.Tensor,
    x_positions: torch.Tensor,
    source_x_position: float,
    background_epsilon: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    forward, _ = forward_backward_components_torch(
        field=predicted_field,
        wavelengths=wavelengths,
        background_epsilon=background_epsilon,
        dx=dx,
    )
    pointwise_error = source_consistency_pointwise_torch(
        forward_component=forward,
        wavelengths=wavelengths,
        source_mask=source_mask,
        x_positions=x_positions,
        source_x_position=source_x_position,
    )
    mask = source_mask.to(torch.bool)
    if mask.numel() == 0 or not torch.any(mask):
        return torch.zeros((), dtype=predicted_field.dtype, device=predicted_field.device)

    mask_values = mask.to(predicted_field.dtype)
    numerator = (pointwise_error * mask_values).sum(dim=1)
    denominator = mask_values.sum(dim=1).clamp_min(1.0)
    valid = torch.any(mask, dim=1)
    if not torch.any(valid):
        return torch.zeros((), dtype=predicted_field.dtype, device=predicted_field.device)
    return (numerator[valid] / denominator[valid]).mean().to(predicted_field.dtype)


def forward_backward_components_torch(
    *,
    field: torch.Tensor,
    wavelengths: torch.Tensor,
    background_epsilon: torch.Tensor,
    dx: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    complex_field = _complex_field_torch(field)
    derivative = _complex_derivative_torch(complex_field, dx)
    k_background = _background_wavenumber_torch(wavelengths, background_epsilon).view(-1, 1)
    safe_k = torch.where(torch.abs(k_background) > 1.0e-12, k_background, torch.ones_like(k_background))
    forward = 0.5 * (complex_field - 1j * derivative / safe_k)
    backward = 0.5 * (complex_field + 1j * derivative / safe_k)
    return forward, backward


def source_consistency_pointwise_torch(
    *,
    forward_component: torch.Tensor,
    wavelengths: torch.Tensor,
    source_mask: torch.Tensor,
    x_positions: torch.Tensor,
    source_x_position: float,
) -> torch.Tensor:
    phase = ((2.0 * math.pi) / wavelengths).view(-1, 1) * (x_positions.view(1, -1) - source_x_position)
    template = torch.exp(1j * phase)
    mask = source_mask.to(torch.bool)
    mask_values = mask.to(forward_component.real.dtype)

    template_energy = (mask_values * torch.abs(template) ** 2).sum(dim=1).clamp_min(1.0e-12)
    alpha = (mask_values * forward_component * torch.conj(template)).sum(dim=1) / template_energy
    fitted_template = alpha.view(-1, 1) * template
    denominator = torch.clamp(torch.abs(fitted_template) ** 2, min=1.0e-12)
    return (torch.abs(forward_component - fitted_template) ** 2) / denominator


def boundary_wave_statistics_numpy(
    *,
    field: np.ndarray,
    wavelengths: np.ndarray,
    boundary_mask: np.ndarray,
    background_epsilon: np.ndarray,
    dx: float,
) -> dict[str, Any]:
    forward, backward = forward_backward_components_numpy(
        field=field,
        wavelengths=wavelengths,
        background_epsilon=background_epsilon,
        dx=dx,
    )
    values = (np.abs(backward) ** 2) / np.maximum(np.abs(forward) ** 2 + np.abs(backward) ** 2, 1.0e-12)
    return masked_statistics_numpy(values, boundary_mask)


def source_consistency_statistics_numpy(
    *,
    field: np.ndarray,
    wavelengths: np.ndarray,
    source_mask: np.ndarray,
    x_positions: np.ndarray,
    source_x_position: float,
    background_epsilon: np.ndarray,
    dx: float,
) -> dict[str, Any]:
    forward, _ = forward_backward_components_numpy(
        field=field,
        wavelengths=wavelengths,
        background_epsilon=background_epsilon,
        dx=dx,
    )
    values = source_consistency_pointwise_numpy(
        forward_component=forward,
        wavelengths=wavelengths,
        source_mask=source_mask,
        x_positions=x_positions,
        source_x_position=source_x_position,
    )
    return masked_statistics_numpy(values, source_mask)


def forward_backward_components_numpy(
    *,
    field: np.ndarray,
    wavelengths: np.ndarray,
    background_epsilon: np.ndarray,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    complex_field = _complex_field_numpy(field)
    derivative = _complex_derivative_numpy(complex_field, dx)
    k_background = _background_wavenumber_numpy(np.asarray(wavelengths, dtype=np.float64), background_epsilon).reshape(-1, 1)
    safe_k = np.where(np.abs(k_background) > 1.0e-12, k_background, np.ones_like(k_background))
    forward = 0.5 * (complex_field - 1j * derivative / safe_k)
    backward = 0.5 * (complex_field + 1j * derivative / safe_k)
    return forward, backward


def source_consistency_pointwise_numpy(
    *,
    forward_component: np.ndarray,
    wavelengths: np.ndarray,
    source_mask: np.ndarray,
    x_positions: np.ndarray,
    source_x_position: float,
) -> np.ndarray:
    wavelength_values = np.asarray(wavelengths, dtype=np.float64).reshape(-1, 1)
    positions = np.asarray(x_positions, dtype=np.float64).reshape(1, -1)
    mask = np.asarray(source_mask, dtype=bool)
    phase = ((2.0 * math.pi) / wavelength_values) * (positions - source_x_position)
    template = np.exp(1j * phase)
    mask_values = mask.astype(np.float64)

    template_energy = np.maximum((mask_values * np.abs(template) ** 2).sum(axis=1), 1.0e-12)
    alpha = (mask_values * forward_component * np.conj(template)).sum(axis=1) / template_energy
    fitted_template = alpha.reshape(-1, 1) * template
    denominator = np.maximum(np.abs(fitted_template) ** 2, 1.0e-12)
    return (np.abs(forward_component - fitted_template) ** 2) / denominator


def masked_statistics_numpy(values: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    value_array = np.asarray(values, dtype=np.float64)
    mask_array = np.asarray(mask, dtype=bool)
    if value_array.ndim == 1:
        value_array = value_array[None, :]
    if mask_array.ndim == 1:
        mask_array = mask_array[None, :]

    sample_mean: list[float] = []
    sample_max: list[float] = []
    for sample_index in range(value_array.shape[0]):
        local_mask = mask_array[sample_index]
        if not np.any(local_mask):
            sample_mean.append(0.0)
            sample_max.append(0.0)
            continue
        local_values = value_array[sample_index][local_mask]
        sample_mean.append(float(np.mean(local_values)))
        sample_max.append(float(np.max(local_values)))

    return {
        "sample_mean": sample_mean,
        "sample_max": sample_max,
        "global_mean": float(np.mean(sample_mean)) if sample_mean else 0.0,
        "global_max": float(np.max(sample_max)) if sample_max else 0.0,
    }


def _complex_field_torch(field: torch.Tensor) -> torch.Tensor:
    return torch.complex(field[..., 0], field[..., 1])


def _complex_field_numpy(field: np.ndarray) -> np.ndarray:
    return np.asarray(field[..., 0], dtype=np.float64) + 1j * np.asarray(field[..., 1], dtype=np.float64)


def _complex_derivative_torch(values: torch.Tensor, dx: float) -> torch.Tensor:
    derivative = torch.zeros_like(values)
    derivative[:, 1:-1] = (values[:, 2:] - values[:, :-2]) / (2.0 * dx)
    derivative[:, 0] = (values[:, 1] - values[:, 0]) / dx
    derivative[:, -1] = (values[:, -1] - values[:, -2]) / dx
    return derivative


def _complex_derivative_numpy(values: np.ndarray, dx: float) -> np.ndarray:
    derivative = np.zeros_like(values, dtype=np.complex128)
    derivative[:, 1:-1] = (values[:, 2:] - values[:, :-2]) / (2.0 * dx)
    derivative[:, 0] = (values[:, 1] - values[:, 0]) / dx
    derivative[:, -1] = (values[:, -1] - values[:, -2]) / dx
    return derivative


def _background_wavenumber_torch(wavelengths: torch.Tensor, background_epsilon: torch.Tensor) -> torch.Tensor:
    background_complex = torch.complex(background_epsilon[0], background_epsilon[1])
    return ((2.0 * math.pi) / wavelengths) * torch.sqrt(background_complex)


def _background_wavenumber_numpy(wavelengths: np.ndarray, background_epsilon: np.ndarray) -> np.ndarray:
    background_complex = complex(float(background_epsilon[0]), float(background_epsilon[1]))
    return ((2.0 * math.pi) / wavelengths) * np.sqrt(background_complex)
