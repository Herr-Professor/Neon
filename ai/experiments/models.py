"""Scalar-observable regressors for the multi-seed study.

Every model follows the same fair-training rules (protocol section 5):
  * features and targets are standardized with scalers fit on the train split only;
  * the validation split is used only for early stopping / hyperparameter choice;
  * test and OOD splits are never seen during fitting.

``fit_model(name, ...)`` returns a ``FittedModel`` whose ``predict`` gives the mean
and, when the model has a native predictive spread, a per-target std
(random forest: across-tree spread; GP: posterior std). The MLP has none; its
uncertainty comes from the seed ensemble assembled by the study harness.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ai.datasets.tabular import SplitArray, StandardScaler, fit_standard_scaler
from ai.models.mlp import MLPRegressor, build_hidden_sizes

MODEL_NAMES = ("ridge", "random_forest", "gaussian_process", "mlp")


@dataclass
class FittedModel:
    name: str
    predict_scaled: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None]]
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    info: dict[str, Any] = field(default_factory=dict)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        mean_s, std_s = self.predict_scaled(self.x_scaler.transform(features))
        mean = self.y_scaler.inverse_transform(mean_s)
        std = None if std_s is None else std_s * self.y_scaler.scale
        return mean, std


def fit_model(
    name: str,
    train: SplitArray,
    val: SplitArray,
    *,
    seed: int,
    config: dict[str, Any] | None = None,
) -> FittedModel:
    config = config or {}
    x_scaler = fit_standard_scaler(train.features)
    y_scaler = fit_standard_scaler(train.targets)
    x_tr, y_tr = x_scaler.transform(train.features), y_scaler.transform(train.targets)
    has_val = val.features.shape[0] > 0
    x_va = x_scaler.transform(val.features) if has_val else x_tr
    y_va = y_scaler.transform(val.targets) if has_val else y_tr

    fitters = {
        "ridge": _fit_ridge,
        "random_forest": _fit_random_forest,
        "gaussian_process": _fit_gaussian_process,
        "mlp": _fit_mlp,
    }
    if name not in fitters:
        raise ValueError(f"unknown model '{name}' (expected one of {MODEL_NAMES})")
    predict_scaled, info = fitters[name](x_tr, y_tr, x_va, y_va, seed=seed, config=config)
    info["validation_used_for_selection"] = has_val
    return FittedModel(name=name, predict_scaled=predict_scaled, x_scaler=x_scaler, y_scaler=y_scaler, info=info)


def _val_mse(predict: Callable[[np.ndarray], np.ndarray], x_va: np.ndarray, y_va: np.ndarray) -> float:
    return float(np.mean((predict(x_va) - y_va) ** 2))


def _fit_ridge(x_tr, y_tr, x_va, y_va, *, seed: int, config: dict[str, Any]):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    alphas = config.get("alphas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    degrees = config.get("degrees", [1, 2, 3])
    best: tuple[float, Any, dict[str, Any]] | None = None
    for degree in degrees:
        for alpha in alphas:
            model = make_pipeline(PolynomialFeatures(degree), Ridge(alpha=alpha))
            model.fit(x_tr, y_tr)
            score = _val_mse(model.predict, x_va, y_va)
            if best is None or score < best[0]:
                best = (score, model, {"degree": degree, "alpha": alpha})
    assert best is not None
    _, model, chosen = best
    return (lambda x: (model.predict(x), None)), {"selected": chosen, "val_mse_scaled": best[0]}


def _fit_random_forest(x_tr, y_tr, x_va, y_va, *, seed: int, config: dict[str, Any]):
    from sklearn.ensemble import RandomForestRegressor

    n_estimators = int(config.get("n_estimators", 300))
    best = None
    for leaf in config.get("min_samples_leaf", [1, 2, 4]):
        model = RandomForestRegressor(
            n_estimators=n_estimators, min_samples_leaf=leaf, random_state=seed, n_jobs=1
        )
        model.fit(x_tr, y_tr)
        score = _val_mse(model.predict, x_va, y_va)
        if best is None or score < best[0]:
            best = (score, model, {"min_samples_leaf": leaf})
    _, model, chosen = best

    def predict(x: np.ndarray):
        per_tree = np.stack([tree.predict(x) for tree in model.estimators_])
        per_tree = per_tree.reshape(per_tree.shape[0], x.shape[0], -1)
        return per_tree.mean(axis=0), per_tree.std(axis=0)

    return predict, {"selected": chosen, "n_estimators": n_estimators, "val_mse_scaled": best[0]}


def _fit_gaussian_process(x_tr, y_tr, x_va, y_va, *, seed: int, config: dict[str, Any]):
    """Independent GP per target; ARD Matern-5/2 + white noise, hyperparameters by
    marginal likelihood on train only."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    n_features = x_tr.shape[1]
    models = []
    convergence_warnings = 0
    for index in range(y_tr.shape[1]):
        # Solver labels are deterministic, so the noise level legitimately runs
        # to its floor; the floor only keeps the Cholesky well-conditioned.
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2), nu=2.5
        ) + WhiteKernel(1e-6, (1e-10, 1e-1))
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=int(config.get("n_restarts", 3)),
            random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            gp.fit(x_tr, y_tr[:, index])
        convergence_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        models.append(gp)

    def predict(x: np.ndarray):
        outputs = [gp.predict(x, return_std=True) for gp in models]
        return np.column_stack([m for m, _ in outputs]), np.column_stack([s for _, s in outputs])

    kernels = [str(gp.kernel_) for gp in models]
    return predict, {"kernels": kernels, "convergence_warnings": convergence_warnings, "val_mse_scaled": _val_mse(lambda x: predict(x)[0], x_va, y_va)}


def _fit_mlp(x_tr, y_tr, x_va, y_va, *, seed: int, config: dict[str, Any]):
    """Model A. With ``config["candidates"]`` (the declared tuning budget, protocol
    section 5) each candidate overrides ``model``/``training`` and is trained with
    the same seed; the lowest validation loss wins, as for ridge and RF. The chosen
    overrides are returned in ``info["selected"]`` so ensemble members reuse them."""
    candidates = config.get("candidates")
    if not candidates:
        return _fit_mlp_single(x_tr, y_tr, x_va, y_va, seed=seed, config=config)
    best = None
    trials = []
    for index, override in enumerate(candidates):
        merged = _merge_mlp_config(config, override)
        predict, info = _fit_mlp_single(x_tr, y_tr, x_va, y_va, seed=seed, config=merged)
        trials.append({"candidate": index, "val_mse_scaled": info["val_mse_scaled"]})
        if best is None or info["val_mse_scaled"] < best[1]["val_mse_scaled"]:
            best = (predict, info, index, override)
    predict, info, index, override = best
    info.update({"selected": override, "selected_index": index, "tuning_trials": trials})
    return predict, info


def mlp_member_config(config: dict[str, Any], selected: dict[str, Any] | None) -> dict[str, Any]:
    """Config for ensemble members: the base MLP config plus the tuned override."""
    base = {k: v for k, v in config.items() if k != "candidates"}
    return _merge_mlp_config(base, selected or {})


def _merge_mlp_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = {k: v for k, v in base.items() if k != "candidates"}
    for section in ("model", "training"):
        merged[section] = {**base.get(section, {}), **override.get(section, {})}
    return merged


def _fit_mlp_single(x_tr, y_tr, x_va, y_va, *, seed: int, config: dict[str, Any]):
    """Same architecture/optimizer as ai/training/workflow.py, trained in memory
    with early stopping on the validation loss; best weights restored."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model_config = config.get("model", {"hidden_sizes": [64, 64], "activation": "tanh"})
    training = config.get("training", {})
    model = MLPRegressor(
        input_dim=x_tr.shape[1],
        output_dim=y_tr.shape[1],
        hidden_sizes=build_hidden_sizes(model_config),
        activation=str(model_config.get("activation", "relu")),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    loss_fn = nn.MSELoss()
    xt = torch.as_tensor(x_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.float32)
    xv = torch.as_tensor(x_va, dtype=torch.float32)
    yv = torch.as_tensor(y_va, dtype=torch.float32)
    batch_size = min(int(training.get("batch_size", 32)), len(xt))
    generator = torch.Generator().manual_seed(seed)

    best_loss, best_epoch, stale = float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    patience = int(training.get("early_stopping_patience", 100))
    epochs = int(training.get("epochs", 2000))
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(xt), generator=generator)
        for start in range(0, len(xt), batch_size):
            idx = order[start : start + batch_size]
            optimizer.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv), yv))
        if val_loss < best_loss - 1e-8:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(x: np.ndarray):
        with torch.no_grad():
            return model(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64), None

    return predict, {"best_epoch": best_epoch, "val_mse_scaled": best_loss, "epochs_run": epoch}
