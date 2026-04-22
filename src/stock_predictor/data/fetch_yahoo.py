from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class FetchResult:
    ticker: str
    interval: str
    start: str
    end: str
    path: Path
    rows: int


def _normalize_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance can return:
    - a normal column Index: Open, High, ...
    - a MultiIndex with (field, ticker) or (ticker, field)
    This function flattens to a single level of standard OHLCV field names.
    """
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = list(df.columns.get_level_values(0))
        lvl1 = list(df.columns.get_level_values(1))

        known = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if any(c in known for c in lvl0):
            df = df.copy()
            df.columns = df.columns.get_level_values(0)
        elif any(c in known for c in lvl1):
            df = df.copy()
            df.columns = df.columns.get_level_values(1)
        else:
            # Fallback: join levels into strings
            df = df.copy()
            df.columns = [" ".join([str(a), str(b)]).strip() for a, b in df.columns.to_list()]

        # If duplicates exist after flattening (rare for single ticker), keep the first.
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()].copy()

    return df


def _safe_date(s: str) -> str:
    # Accepts YYYY-MM-DD and returns same if valid.
    datetime.strptime(s, "%Y-%m-%d")
    return s


def raw_cache_path(raw_dir: Path, ticker: str, start: str, end: str, interval: str) -> Path:
    ticker = ticker.upper()
    return raw_dir / f"{ticker}_{interval}_{start}_{end}.csv"


def latest_cached_raw(raw_dir: Path, ticker: str) -> Optional[Path]:
    """
    Return the most recently modified cached raw CSV for this ticker, if any.
    Useful as an offline fallback when Yahoo is unreachable.
    """
    ticker = ticker.upper()
    candidates: List[Path] = sorted(
        raw_dir.glob(f"{ticker}_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def fetch_yahoo_ohlcv(
    raw_dir: Path,
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    force: bool = False,
) -> FetchResult:
    start = _safe_date(start)
    end = _safe_date(end)
    cache = raw_cache_path(raw_dir, ticker=ticker, start=start, end=end, interval=interval)

    if cache.exists() and not force:
        df = pd.read_csv(cache)
        return FetchResult(ticker=ticker.upper(), interval=interval, start=start, end=end, path=cache, rows=len(df))

    df = yf.download(
        tickers=ticker.upper(),
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker} in range {start}..{end} ({interval}).")

    df = _normalize_yfinance_columns(df)
    df = df.reset_index()
    # yfinance sometimes returns 'Date' or 'Datetime' depending on interval.
    if "Datetime" in df.columns and "Date" not in df.columns:
        df = df.rename(columns={"Datetime": "Date"})
    if "Date" not in df.columns and "index" in df.columns:
        # Some pandas resets use 'index' if the index was unnamed.
        df = df.rename(columns={"index": "Date"})

    # Standardize columns.
    expected = {"Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"}
    missing = expected.difference(set(df.columns))
    if missing:
        raise RuntimeError(f"Missing columns from Yahoo response: {sorted(missing)}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return FetchResult(ticker=ticker.upper(), interval=interval, start=start, end=end, path=cache, rows=len(df))


def load_raw_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError("CSV must contain a 'Date' column.")
    df["Date"] = pd.to_datetime(df["Date"], utc=False)
    df = df.sort_values("Date").reset_index(drop=True)
    return df

