from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


@dataclass(frozen=True)
class Dataset:
    df: pd.DataFrame
    feature_cols: list[str]
    target_col: str


def make_features(raw_df: pd.DataFrame) -> Dataset:
    """
    Build a supervised dataset to predict next-day return.

    Input columns expected: Date, Open, High, Low, Close, Adj Close, Volume
    """
    df = raw_df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    adj = df["Adj Close"].astype(float)
    vol = df["Volume"].astype(float)

    df["return_1d"] = adj.pct_change()
    df["log_return_1d"] = np.log(adj).diff()

    for w in (5, 10, 20, 50):
        df[f"sma_{w}"] = adj.rolling(window=w, min_periods=w).mean()
        df[f"price_sma_ratio_{w}"] = adj / df[f"sma_{w}"]

    df["ema_12"] = _ema(adj, 12)
    df["ema_26"] = _ema(adj, 26)
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = _ema(df["macd"], 9)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["rsi_14"] = _rsi(adj, 14)

    df["volatility_10"] = df["return_1d"].rolling(window=10, min_periods=10).std()
    df["volatility_20"] = df["return_1d"].rolling(window=20, min_periods=20).std()

    df["volume_sma_20"] = vol.rolling(window=20, min_periods=20).mean()
    df["volume_z_20"] = (vol - df["volume_sma_20"]) / vol.rolling(window=20, min_periods=20).std()

    # Targets
    df["target_return_1d"] = df["return_1d"].shift(-1)
    df["target_up_1d"] = (df["target_return_1d"] > 0).astype(int)

    feature_cols = [
        "return_1d",
        "log_return_1d",
        "sma_5",
        "sma_10",
        "sma_20",
        "sma_50",
        "price_sma_ratio_5",
        "price_sma_ratio_10",
        "price_sma_ratio_20",
        "price_sma_ratio_50",
        "ema_12",
        "ema_26",
        "macd",
        "macd_signal",
        "macd_hist",
        "rsi_14",
        "volatility_10",
        "volatility_20",
        "volume_z_20",
    ]
    target_col = "target_return_1d"

    # Clean rows that can't be used for supervised training
    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    return Dataset(df=df, feature_cols=feature_cols, target_col=target_col)


def train_test_split_time(df: pd.DataFrame, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not (0.5 <= train_ratio < 1.0):
        raise ValueError("train_ratio must be in [0.5, 1.0).")
    n = len(df)
    cut = int(n * train_ratio)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)

