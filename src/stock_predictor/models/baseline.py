from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


ModelType = Literal["hgb", "rf", "ridge"]


def build_model(model_type: ModelType) -> Pipeline:
    if model_type == "hgb":
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_depth=6,
            max_iter=500,
            random_state=42,
        )
    elif model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=600,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == "ridge":
        model = Ridge(alpha=2.0, random_state=42)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


@dataclass(frozen=True)
class FitResult:
    model: Pipeline
    model_type: str
    feature_cols: list[str]
    target_col: str


def fit_regressor(
    df_train: pd.DataFrame, feature_cols: list[str], target_col: str, model_type: ModelType
) -> FitResult:
    X = df_train[feature_cols]
    y = df_train[target_col].astype(float)

    model = build_model(model_type)
    model.fit(X, y)
    return FitResult(model=model, model_type=model_type, feature_cols=feature_cols, target_col=target_col)


def predict(model: Pipeline, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return model.predict(df[feature_cols])


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_up = y_true > 0
    pred_up = y_pred > 0
    return float(np.mean(true_up == pred_up))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - (np.sum(err**2) / denom)) if denom > 0 else float("nan")
    dir_acc = directional_accuracy(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2, "directional_accuracy": dir_acc}

