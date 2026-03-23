from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.datasets.tabular import StandardScaler
from ai.field_models.centerline import HybridCenterlineNet


@dataclass(frozen=True)
class HybridPredictionResult:
    scalar_predictions: np.ndarray
    field_predictions: np.ndarray | None
    in_training_domain: np.ndarray


class HybridPredictor:
    def __init__(
        self,
        *,
        model: HybridCenterlineNet,
        feature_columns: list[str],
        scalar_target_columns: list[str],
        feature_scaler: StandardScaler,
        scalar_target_scaler: StandardScaler,
        field_scaler: StandardScaler,
        feature_domain_min: np.ndarray,
        feature_domain_max: np.ndarray,
        x_positions: np.ndarray,
        background_epsilon: np.ndarray,
        slab_center_x: float,
        losses: dict[str, Any] | None = None,
        physics_regions: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.feature_columns = feature_columns
        self.scalar_target_columns = scalar_target_columns
        self.feature_scaler = feature_scaler
        self.scalar_target_scaler = scalar_target_scaler
        self.field_scaler = field_scaler
        self.feature_domain_min = feature_domain_min
        self.feature_domain_max = feature_domain_max
        self.x_positions = x_positions
        self.background_epsilon = background_epsilon
        self.slab_center_x = slab_center_x
        self.losses = dict(losses or {})
        self.physics_regions = dict(physics_regions or {})
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, *, device: str = "cpu") -> "HybridPredictor":
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_config = checkpoint["model_config"]
        model = HybridCenterlineNet(
            feature_dim=int(checkpoint["input_dim"]),
            scalar_output_dim=int(checkpoint["scalar_output_dim"]),
            latent_dim=int(model_config["latent_dim"]),
            encoder_hidden_sizes=[int(value) for value in model_config["encoder_hidden_sizes"]],
            scalar_hidden_sizes=[int(value) for value in model_config["scalar_hidden_sizes"]],
            field_hidden_sizes=[int(value) for value in model_config["field_hidden_sizes"]],
            wavelength_index=int(checkpoint["wavelength_index"]),
            x_min=float(checkpoint["x_positions"][0]),
            x_max=float(checkpoint["x_positions"][-1]),
            activation=str(model_config.get("activation", "relu")),
            dropout=float(model_config.get("dropout", 0.0)),
            use_wave_features=bool(model_config.get("use_wave_features", True)),
        )
        model.load_state_dict(checkpoint["state_dict"])
        return cls(
            model=model,
            feature_columns=list(checkpoint["feature_columns"]),
            scalar_target_columns=list(checkpoint["scalar_target_columns"]),
            feature_scaler=StandardScaler.from_dict(checkpoint["feature_scaler"]),
            scalar_target_scaler=StandardScaler.from_dict(checkpoint["scalar_target_scaler"]),
            field_scaler=StandardScaler.from_dict(checkpoint["field_scaler"]),
            feature_domain_min=np.asarray(checkpoint["feature_domain"]["min"], dtype=np.float64),
            feature_domain_max=np.asarray(checkpoint["feature_domain"]["max"], dtype=np.float64),
            x_positions=np.asarray(checkpoint["x_positions"], dtype=np.float64),
            background_epsilon=np.asarray(checkpoint["background_epsilon"], dtype=np.float64),
            slab_center_x=float(checkpoint["slab_center_x"]),
            losses=dict(checkpoint.get("losses", {})),
            physics_regions=dict(checkpoint.get("physics_regions", {})),
            device=device,
        )

    def predict_scalars(self, features: np.ndarray | list[list[float]] | list[float]) -> HybridPredictionResult:
        values = self._as_feature_array(features)
        normalized = self.feature_scaler.transform(values)
        with torch.no_grad():
            scalar_prediction_norm = self.model.predict_scalars(
                torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
            ).cpu().numpy()
        scalar_prediction = self.scalar_target_scaler.inverse_transform(scalar_prediction_norm)
        return HybridPredictionResult(
            scalar_predictions=scalar_prediction,
            field_predictions=None,
            in_training_domain=self._in_training_domain(values),
        )

    def predict_full(self, features: np.ndarray | list[list[float]] | list[float]) -> HybridPredictionResult:
        values = self._as_feature_array(features)
        epsilon_profile = self._build_epsilon_profile(values)
        normalized = self.feature_scaler.transform(values)
        with torch.no_grad():
            prediction = self.model(
                normalized_features=torch.as_tensor(normalized, dtype=torch.float32, device=self.device),
                raw_features=torch.as_tensor(values, dtype=torch.float32, device=self.device),
                x_positions=torch.as_tensor(self.x_positions, dtype=torch.float32, device=self.device),
                epsilon_profile=torch.as_tensor(epsilon_profile, dtype=torch.float32, device=self.device),
            )
        scalar_prediction = self.scalar_target_scaler.inverse_transform(prediction["scalar"].cpu().numpy())
        field_prediction = self.field_scaler.inverse_transform(prediction["field"].cpu().numpy())
        return HybridPredictionResult(
            scalar_predictions=scalar_prediction,
            field_predictions=field_prediction,
            in_training_domain=self._in_training_domain(values),
        )

    def _as_feature_array(self, features: np.ndarray | list[list[float]] | list[float]) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected {len(self.feature_columns)} features, received array with shape {values.shape}."
            )
        return values

    def _build_epsilon_profile(self, features: np.ndarray) -> np.ndarray:
        thickness_index = self.feature_columns.index("thickness")
        epsilon_real_index = self.feature_columns.index("epsilon_real")
        epsilon_imag_index = self.feature_columns.index("epsilon_imag") if "epsilon_imag" in self.feature_columns else -1

        epsilon_profile = np.tile(self.background_epsilon.reshape(1, 1, 2), (features.shape[0], self.x_positions.shape[0], 1))
        for sample_index in range(features.shape[0]):
            thickness = float(features[sample_index, thickness_index])
            slab_epsilon = np.asarray(
                [
                    float(features[sample_index, epsilon_real_index]),
                    float(features[sample_index, epsilon_imag_index]) if epsilon_imag_index >= 0 else 0.0,
                ],
                dtype=np.float64,
            )
            left_edge = self.slab_center_x - 0.5 * thickness
            right_edge = self.slab_center_x + 0.5 * thickness
            inside = (self.x_positions >= left_edge) & (self.x_positions <= right_edge)
            epsilon_profile[sample_index, inside] = slab_epsilon
        return epsilon_profile

    def _in_training_domain(self, values: np.ndarray) -> np.ndarray:
        return np.all((values >= self.feature_domain_min) & (values <= self.feature_domain_max), axis=1)
