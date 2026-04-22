from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from stock_predictor.config import paths
from stock_predictor.data.fetch_yahoo import fetch_yahoo_ohlcv, load_raw_csv, latest_cached_raw
from stock_predictor.data.features import Dataset, make_features, train_test_split_time
from stock_predictor.eval.backtest import run_long_cash_backtest, save_backtest_report
from stock_predictor.io import ModelArtifact, load_joblib, save_artifact_json, save_joblib, try_load_latest_model
from stock_predictor.models.baseline import FitResult, fit_regressor, predict as model_predict, regression_metrics


app = typer.Typer(add_completion=False, help="AI Stock Market Predictor (Final Year Project)")
console = Console()

def _parse_tickers(tickers: List[str]) -> List[str]:
    out: List[str] = []
    for t in tickers:
        # PowerShell may turn "AAPL,MSFT" into two args, or the CLI may receive
        # "AAPL MSFT" as a single string depending on quoting. Support both.
        normalized = t.replace(",", " ")
        parts = [p.strip().upper().replace(" ", "") for p in normalized.split() if p.strip()]
        out.extend(parts)
    # de-duplicate while preserving order
    seen = set()
    uniq: List[str] = []
    for t in out:
        if t not in seen:
            uniq.append(t)
            seen.add(t)
    if not uniq:
        raise typer.BadParameter("Provide at least one ticker.")
    return uniq


def _today_str() -> str:
    return date.today().strftime("%Y-%m-%d")


def _days_ago_str(days: int) -> str:
    return (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")


def _load_or_fetch_raw(
    ticker: str,
    start: str,
    end: str,
    interval: str,
    raw_path: Optional[Path],
    force: bool,
) -> Path:
    p = paths()
    if raw_path is not None:
        if not raw_path.exists():
            raise typer.BadParameter(f"raw_path does not exist: {raw_path}")
        return raw_path
    try:
        r = fetch_yahoo_ohlcv(p.data_raw, ticker=ticker, start=start, end=end, interval=interval, force=force)
        return r.path
    except RuntimeError as exc:
        cached = latest_cached_raw(p.data_raw, ticker)
        if cached is None:
            raise typer.BadParameter(
                f"Could not download data for {ticker} in range {start}..{end} ({interval}): {exc}. "
                "Check your internet connection, or run 'fetch' once when online to create a cache."
            )
        console.print(
            f"[yellow]Warning:[/yellow] using cached data file {cached} "
            f"for {ticker} because live download failed ({exc})."
        )
        return cached


def _processed_dataset_path(ticker: str, start: str, end: str, interval: str) -> Path:
    p = paths()
    return p.data_processed / f"{ticker.upper()}_{interval}_{start}_{end}_dataset.csv"


def _model_path(ticker: str, model_type: str) -> Path:
    p = paths()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return p.models / f"{ticker.upper()}_{model_type}_{ts}.joblib"


def _artifact_path(model_path: Path) -> Path:
    return model_path.with_suffix(".artifact.json")


@app.command()
def fetch(
    ticker: List[str] = typer.Option(
        ...,
        help="One or more tickers. You can repeat --ticker or pass comma-separated (e.g., AAPL,MSFT).",
    ),
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD (exclusive in Yahoo API behavior)"),
    interval: str = typer.Option("1d", help="Yahoo interval (1d, 1h, etc.)"),
    force: bool = typer.Option(False, help="Ignore cache and re-download"),
):
    """Download OHLCV from Yahoo Finance and cache it to data/raw/."""
    p = paths()
    tickers = _parse_tickers(ticker)
    for t in tickers:
        r = fetch_yahoo_ohlcv(p.data_raw, ticker=t, start=start, end=end, interval=interval, force=force)
        console.print(f"[green]Saved[/green] {t}: {r.rows} rows to {r.path}")


@app.command("build-dataset")
def build_dataset(
    ticker: List[str] = typer.Option(
        ...,
        help="One or more tickers. Repeat --ticker or pass comma-separated.",
    ),
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    interval: str = typer.Option("1d", help="Yahoo interval"),
    raw_path: Optional[Path] = typer.Option(None, help="Use an existing CSV instead of fetching"),
    force: bool = typer.Option(False, help="Ignore cache and re-download"),
):
    """Create a processed ML dataset with engineered features."""
    tickers = _parse_tickers(ticker)
    if raw_path is not None and len(tickers) != 1:
        raise typer.BadParameter("raw_path can only be used with a single ticker.")

    for t in tickers:
        raw_csv = _load_or_fetch_raw(t, start, end, interval, raw_path, force)
        raw_df = load_raw_csv(raw_csv)
        ds = make_features(raw_df)

        out = _processed_dataset_path(t, start, end, interval)
        out.parent.mkdir(parents=True, exist_ok=True)
        ds.df.to_csv(out, index=False)
        console.print(f"[green]Dataset saved[/green] {t} to {out} ({len(ds.df)} rows)")


@app.command()
def train(
    ticker: List[str] = typer.Option(
        ...,
        help="One or more tickers. Repeat --ticker or pass comma-separated.",
    ),
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    interval: str = typer.Option("1d", help="Yahoo interval"),
    model: str = typer.Option("hgb", help="Model type: hgb | rf | ridge"),
    train_ratio: float = typer.Option(0.8, help="Train ratio for time split"),
    raw_path: Optional[Path] = typer.Option(None, help="Use an existing CSV instead of fetching"),
    force: bool = typer.Option(False, help="Ignore cache and re-download"),
):
    """Train a baseline ML model and save it to models/."""
    tickers = _parse_tickers(ticker)
    if raw_path is not None and len(tickers) != 1:
        raise typer.BadParameter("raw_path can only be used with a single ticker.")

    for t in tickers:
        raw_csv = _load_or_fetch_raw(t, start, end, interval, raw_path, force)
        raw_df = load_raw_csv(raw_csv)
        ds = make_features(raw_df)
        ds_path = _processed_dataset_path(t, start, end, interval)
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        ds.df.to_csv(ds_path, index=False)
        df_train, df_test = train_test_split_time(ds.df, train_ratio=train_ratio)

        fit = fit_regressor(df_train, ds.feature_cols, ds.target_col, model_type=model)  # type: ignore[arg-type]
        y_pred = model_predict(fit.model, df_test, ds.feature_cols)
        metrics = regression_metrics(df_test[ds.target_col].values, y_pred)

        model_path = _model_path(t, model)
        save_joblib(model_path, fit)

        artifact = ModelArtifact(
            model_type=model,
            ticker=t.upper(),
            start=start,
            end=end,
            features=ds.feature_cols,
            target=ds.target_col,
            created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            train_rows=len(df_train),
            test_rows=len(df_test),
            metrics=metrics,
        )
        save_artifact_json(_artifact_path(model_path), artifact)

        table = Table(title=f"Training metrics (test split) - {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        for k, v in metrics.items():
            table.add_row(k, f"{v:.6f}" if isinstance(v, float) else str(v))
        console.print(table)
        console.print(f"[green]Dataset saved[/green] {t} to {ds_path}")
        console.print(f"[green]Model saved[/green] {t} to {model_path}")


@app.command()
def backtest(
    ticker: List[str] = typer.Option(
        ...,
        help="One or more tickers. Repeat --ticker or pass comma-separated.",
    ),
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    interval: str = typer.Option("1d", help="Yahoo interval"),
    model_path: Optional[Path] = typer.Option(None, help="Path to a saved .joblib model (defaults to latest)"),
    threshold: float = typer.Option(0.0, help="Long if predicted return > threshold"),
    transaction_cost_bps: float = typer.Option(0.0, help="Transaction cost when position changes (bps)"),
    period: str = typer.Option("test", help="Backtest period: test | all"),
    train_ratio: float = typer.Option(0.8, help="Train ratio used to define the test period"),
):
    """Run a simple long/cash backtest on the dataset implied by start/end."""
    p = paths()
    tickers = _parse_tickers(ticker)
    if model_path is not None and len(tickers) != 1:
        raise typer.BadParameter("model_path can only be used with a single ticker.")

    if period not in {"test", "all"}:
        raise typer.BadParameter("period must be one of: test, all")

    for t in tickers:
        ds_path = _processed_dataset_path(t, start, end, interval)
        if not ds_path.exists():
            raw_csv = _load_or_fetch_raw(t, start, end, interval, raw_path=None, force=False)
            raw_df = load_raw_csv(raw_csv)
            ds = make_features(raw_df)
            ds_path.parent.mkdir(parents=True, exist_ok=True)
            ds.df.to_csv(ds_path, index=False)

        df = pd.read_csv(ds_path)
        if period == "test":
            _, df = train_test_split_time(df, train_ratio=train_ratio)

        mp = model_path
        if mp is None:
            mp = try_load_latest_model(p.models, t)
            if mp is None:
                console.print(f"[yellow]Warning:[/yellow] no saved model found for {t} in models/. Skipping.")
                continue

        fit: FitResult = load_joblib(mp)
        df["pred_return_1d"] = model_predict(fit.model, df, fit.feature_cols)

        bt, summary = run_long_cash_backtest(
            df,
            pred_col="pred_return_1d",
            target_col=fit.target_col,
            threshold=threshold,
            transaction_cost_bps=transaction_cost_bps,
        )

        prefix = f"{t.upper()}_{Path(mp).stem}_thr{threshold}_{period}".replace(".", "p")
        out = save_backtest_report(bt, summary, out_dir=p.reports, prefix=prefix)

        table = Table(title=f"Backtest summary - {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_row("total_return", f"{summary.total_return:.4f}")
        table.add_row("cagr", f"{summary.cagr:.4f}")
        table.add_row("sharpe", f"{summary.sharpe:.4f}")
        table.add_row("max_drawdown", f"{summary.max_drawdown:.4f}")
        console.print(table)
        console.print(f"[green]Report saved[/green] {t} to {out['summary']}")
        console.print(f"[green]Equity plot saved[/green] {t} to {out['plot']}")


@app.command("predict")
def predict_cmd(
    ticker: List[str] = typer.Option(
        ...,
        help="One or more tickers. Repeat --ticker or pass comma-separated.",
    ),
    model_path: Optional[Path] = typer.Option(None, help="Path to a saved .joblib model (defaults to latest)"),
    lookback_days: int = typer.Option(800, help="Days of history to fetch for building indicators"),
):
    """Predict the next-day return for the most recent available day."""
    p = paths()
    tickers = _parse_tickers(ticker)
    if model_path is not None and len(tickers) != 1:
        raise typer.BadParameter("model_path can only be used with a single ticker.")

    end = _today_str()
    start = _days_ago_str(lookback_days)

    for t in tickers:
        mp = model_path
        if mp is None:
            mp = try_load_latest_model(p.models, t)
            if mp is None:
                console.print(f"[yellow]Warning:[/yellow] no saved model found for {t} in models/. Skipping.")
                continue

        fit: FitResult = load_joblib(mp)

        try:
            raw = fetch_yahoo_ohlcv(p.data_raw, ticker=t, start=start, end=end, interval="1d", force=False).path
        except RuntimeError as exc:
            cached = latest_cached_raw(p.data_raw, t)
            if cached is None:
                raise typer.BadParameter(
                    f"Could not download latest data for {t}: {exc}. "
                    "Check your internet connection, or run 'fetch' at least once when online."
                )
            console.print(
                f"[yellow]Warning:[/yellow] using cached data file {cached} "
                f"because live download failed ({exc})."
            )
            raw = cached

        raw_df = load_raw_csv(raw)
        ds: Dataset = make_features(raw_df)
        if ds.df.empty:
            raise RuntimeError("Not enough data to build features. Increase lookback_days.")

        last_row = ds.df.iloc[[-1]].copy()
        pred = float(model_predict(fit.model, last_row, fit.feature_cols)[0])
        pred_dir = "UP" if pred > 0 else "DOWN"
        last_date = pd.to_datetime(last_row["Date"].values[0]).strftime("%Y-%m-%d")

        table = Table(title=f"Prediction for {t.upper()} (next-day return)")
        table.add_column("field")
        table.add_column("value", justify="right")
        table.add_row("model", Path(mp).name)
        table.add_row("as_of_date", last_date)
        table.add_row("pred_return_1d", f"{pred:.6f}")
        table.add_row("pred_direction", pred_dir)
        console.print(table)


if __name__ == "__main__":
    app()

