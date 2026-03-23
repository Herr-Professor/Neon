from __future__ import annotations

import math

import torch
from torch import nn


class HybridCenterlineNet(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        scalar_output_dim: int,
        latent_dim: int,
        encoder_hidden_sizes: list[int],
        scalar_hidden_sizes: list[int],
        field_hidden_sizes: list[int],
        wavelength_index: int,
        x_min: float,
        x_max: float,
        activation: str = "relu",
        dropout: float = 0.0,
        use_wave_features: bool = True,
    ) -> None:
        super().__init__()
        self.wavelength_index = wavelength_index
        self.x_min = x_min
        self.x_max = x_max
        self.use_wave_features = use_wave_features
        self.encoder = _make_mlp(
            input_dim=feature_dim,
            output_dim=latent_dim,
            hidden_sizes=encoder_hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        self.scalar_head = _make_mlp(
            input_dim=latent_dim,
            output_dim=scalar_output_dim,
            hidden_sizes=scalar_hidden_sizes,
            activation=activation,
            dropout=dropout,
        )
        coordinate_feature_dim = 3 if use_wave_features else 1
        field_input_dim = latent_dim + coordinate_feature_dim + 2
        self.field_head = _make_mlp(
            input_dim=field_input_dim,
            output_dim=2,
            hidden_sizes=field_hidden_sizes,
            activation=activation,
            dropout=dropout,
        )

    def forward(
        self,
        normalized_features: torch.Tensor,
        raw_features: torch.Tensor,
        x_positions: torch.Tensor,
        epsilon_profile: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        latent = self.encoder(normalized_features)
        scalar_prediction = self.scalar_head(latent)

        batch_size = normalized_features.shape[0]
        coordinate_features = self._coordinate_features(
            x_positions=x_positions,
            wavelengths=raw_features[:, self.wavelength_index],
        ).expand(batch_size, -1, -1)
        latent_expanded = latent.unsqueeze(1).expand(-1, x_positions.shape[0], -1)
        field_input = torch.cat([latent_expanded, coordinate_features, epsilon_profile], dim=-1)
        field_prediction = self.field_head(field_input.reshape(batch_size * x_positions.shape[0], -1))
        field_prediction = field_prediction.reshape(batch_size, x_positions.shape[0], 2)

        return {"scalar": scalar_prediction, "field": field_prediction}

    def predict_scalars(self, normalized_features: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(normalized_features)
        return self.scalar_head(latent)

    def _coordinate_features(self, x_positions: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        x_range = max(self.x_max - self.x_min, 1.0e-12)
        x_normalized = ((x_positions - self.x_min) / x_range) * 2.0 - 1.0
        x_normalized = x_normalized.view(1, -1, 1)
        if not self.use_wave_features:
            return x_normalized

        phase = (2.0 * math.pi * x_positions.view(1, -1)) / wavelengths.view(-1, 1)
        sin_feature = torch.sin(phase).unsqueeze(-1)
        cos_feature = torch.cos(phase).unsqueeze(-1)
        return torch.cat([x_normalized.expand(wavelengths.shape[0], -1, -1), sin_feature, cos_feature], dim=-1)


def _make_mlp(
    *,
    input_dim: int,
    output_dim: int,
    hidden_sizes: list[int],
    activation: str,
    dropout: float,
) -> nn.Sequential:
    if not hidden_sizes:
        raise ValueError("Hidden sizes must not be empty.")

    activation_layer = _activation(activation)
    layer_sizes = [input_dim, *hidden_sizes, output_dim]
    layers: list[nn.Module] = []
    for index in range(len(layer_sizes) - 2):
        layers.append(nn.Linear(layer_sizes[index], layer_sizes[index + 1]))
        layers.append(activation_layer())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
    return nn.Sequential(*layers)


def _activation(name: str) -> type[nn.Module]:
    activations: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
    }
    normalized = name.lower()
    if normalized not in activations:
        raise ValueError(f"Unsupported activation '{name}'.")
    return activations[normalized]
