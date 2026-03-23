from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ai.datasets.tabular import StandardScaler
from ai.models.mlp import MLPRegressor, build_hidden_sizes


@dataclass(frozen=True)
class PredictionResult:
    predictions: np.ndarray
    in_training_domain: np.ndarray


class SurrogatePredictor:
    def __init__(
        self,
        *,
        model: MLPRegressor,
        feature_columns: list[str],
        target_columns: list[str],
        feature_scaler: StandardScaler,
        target_scaler: StandardScaler,
        feature_domain_min: np.ndarray,
        feature_domain_max: np.ndarray,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.feature_columns = feature_columns
        self.target_columns = target_columns
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.feature_domain_min = feature_domain_min
        self.feature_domain_max = feature_domain_max
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, *, device: str = "cpu") -> "SurrogatePredictor":
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_config = checkpoint["model_config"]
        model = MLPRegressor(
            input_dim=int(checkpoint["input_dim"]),
            output_dim=int(checkpoint["output_dim"]),
            hidden_sizes=build_hidden_sizes(model_config),
            activation=str(model_config.get("activation", "relu")),
            dropout=float(model_config.get("dropout", 0.0)),
        )
        model.load_state_dict(checkpoint["state_dict"])
        return cls(
            model=model,
            feature_columns=list(checkpoint["feature_columns"]),
            target_columns=list(checkpoint["target_columns"]),
            feature_scaler=StandardScaler.from_dict(checkpoint["feature_scaler"]),
            target_scaler=StandardScaler.from_dict(checkpoint["target_scaler"]),
            feature_domain_min=np.asarray(checkpoint["feature_domain"]["min"], dtype=np.float64),
            feature_domain_max=np.asarray(checkpoint["feature_domain"]["max"], dtype=np.float64),
            device=device,
        )

    def predict(self, features: np.ndarray | list[list[float]] | list[float]) -> PredictionResult:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected {len(self.feature_columns)} features, received array with shape {values.shape}."
            )

        normalized = self.feature_scaler.transform(values)
        with torch.no_grad():
            inputs = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
            prediction_normalized = self.model(inputs).cpu().numpy()
        prediction = self.target_scaler.inverse_transform(prediction_normalized)
        in_domain = np.all(
            (values >= self.feature_domain_min) & (values <= self.feature_domain_max),
            axis=1,
        )
        return PredictionResult(predictions=prediction, in_training_domain=in_domain)

    def predict_dicts(self, features: np.ndarray) -> list[dict[str, float | bool]]:
        result = self.predict(features)
        rows: list[dict[str, float | bool]] = []
        for index in range(result.predictions.shape[0]):
            row: dict[str, float | bool] = {
                target: float(result.predictions[index, column])
                for column, target in enumerate(self.target_columns)
            }
            row["in_training_domain"] = bool(result.in_training_domain[index])
            rows.append(row)
        return rows
