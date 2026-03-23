from __future__ import annotations

from typing import Iterable

from torch import nn


def build_hidden_sizes(model_config: dict) -> list[int]:
    if "hidden_sizes" in model_config:
        hidden_sizes = [int(value) for value in model_config["hidden_sizes"]]
    else:
        width = int(model_config.get("width", 64))
        depth = int(model_config.get("depth", 2))
        hidden_sizes = [width] * depth
    if not hidden_sizes:
        raise ValueError("The surrogate model must include at least one hidden layer.")
    return hidden_sizes


class MLPRegressor(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Iterable[int],
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        activation_layer = _activation_layer(activation)
        layer_sizes = [input_dim, *hidden_sizes, output_dim]
        layers: list[nn.Module] = []

        for index in range(len(layer_sizes) - 2):
            layers.append(nn.Linear(layer_sizes[index], layer_sizes[index + 1]))
            layers.append(activation_layer())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def _activation_layer(name: str) -> type[nn.Module]:
    normalized = name.lower()
    activations: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
    }
    if normalized not in activations:
        raise ValueError(f"Unsupported activation '{name}'.")
    return activations[normalized]
