from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai.hybrid.inference import HybridPredictor
from ai.inference.surrogate import SurrogatePredictor
from ai.utils import load_json


@dataclass(frozen=True)
class EnsemblePredictionResult:
    mean_predictions: np.ndarray
    std_predictions: np.ndarray
    member_predictions: np.ndarray
    in_training_domain: np.ndarray
    mean_field_predictions: np.ndarray | None
    field_std_predictions: np.ndarray | None
    member_field_predictions: np.ndarray | None


class EnsembleScalarPredictor:
    def __init__(
        self,
        *,
        model_family: str,
        model_label: str,
        target_columns: list[str],
        members: list[Any],
    ) -> None:
        self.model_family = model_family
        self.model_label = model_label
        self.target_columns = target_columns
        self.members = members

    @classmethod
    def from_manifest(cls, manifest_path: Path, *, device: str = "cpu") -> "EnsembleScalarPredictor":
        manifest = load_json(manifest_path)
        model_family = str(manifest["model_family"])
        if model_family == "baseline":
            members = [
                SurrogatePredictor.from_checkpoint(Path(checkpoint_path), device=device)
                for checkpoint_path in manifest["member_checkpoints"]
            ]
            target_columns = list(members[0].target_columns)
        elif model_family == "hybrid":
            members = [
                HybridPredictor.from_checkpoint(Path(checkpoint_path), device=device)
                for checkpoint_path in manifest["member_checkpoints"]
            ]
            target_columns = list(members[0].scalar_target_columns)
        else:
            raise ValueError(f"Unsupported ensemble model family: {model_family}")

        return cls(
            model_family=model_family,
            model_label=str(manifest.get("model_label", model_family)),
            target_columns=target_columns,
            members=members,
        )

    def predict(self, features: np.ndarray | list[list[float]] | list[float]) -> EnsemblePredictionResult:
        member_predictions: list[np.ndarray] = []
        member_fields: list[np.ndarray] = []
        in_training_domain: np.ndarray | None = None

        if self.model_family == "baseline":
            for member in self.members:
                result = member.predict(features)
                member_predictions.append(result.predictions)
                if in_training_domain is None:
                    in_training_domain = np.array(result.in_training_domain, copy=True)
            stacked = np.stack(member_predictions, axis=0)
            return EnsemblePredictionResult(
                mean_predictions=np.mean(stacked, axis=0),
                std_predictions=np.std(stacked, axis=0, ddof=0),
                member_predictions=stacked,
                in_training_domain=np.asarray(in_training_domain, dtype=bool),
                mean_field_predictions=None,
                field_std_predictions=None,
                member_field_predictions=None,
            )

        for member in self.members:
            result = member.predict_full(features)
            member_predictions.append(result.scalar_predictions)
            member_fields.append(result.field_predictions)
            if in_training_domain is None:
                in_training_domain = np.array(result.in_training_domain, copy=True)

        stacked_predictions = np.stack(member_predictions, axis=0)
        stacked_fields = np.stack(member_fields, axis=0)
        return EnsemblePredictionResult(
            mean_predictions=np.mean(stacked_predictions, axis=0),
            std_predictions=np.std(stacked_predictions, axis=0, ddof=0),
            member_predictions=stacked_predictions,
            in_training_domain=np.asarray(in_training_domain, dtype=bool),
            mean_field_predictions=np.mean(stacked_fields, axis=0),
            field_std_predictions=np.std(stacked_fields, axis=0, ddof=0),
            member_field_predictions=stacked_fields,
        )
