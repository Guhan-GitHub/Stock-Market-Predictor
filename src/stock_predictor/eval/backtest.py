from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # avoid Tkinter/GUI backend issues on Windows
import matplotlib.pyplot as plt
import pandas as pd

from stock_predictor.eval.metrics import BacktestSummary, cagr, max_drawdown, sharpe_ratio


def run_long_cash_backtest(
    df: pd.DataFrame,
    pred_col: str = "pred_return_1d",
    target_col: str = "target_return_1d",
    threshold: float = 0.0,
    transaction_cost_bps: float = 0.0,
) -> Tuple[pd.DataFrame, BacktestSummary]:
    """
    A minimal backtest:
    - If predicted next-day return > threshold => hold long for the next day, else stay in cash.
    - Uses next-day realized return in `target_col` (already aligned as r_{t+1}).
    - Optional transaction cost applied when position changes (in basis points).
    """
    bt = df[["Date", pred_col, target_col]].copy()
    bt = bt.dropna().reset_index(drop=True)
    bt["Date"] = pd.to_datetime(bt["Date"])
    bt = bt.sort_values("Date").reset_index(drop=True)

    bt["position"] = (bt[pred_col] > threshold).astype(int)
    bt["pos_change"] = bt["position"].diff().abs().fillna(0)
    bt["cost"] = bt["pos_change"] * (transaction_cost_bps / 10000.0)
    bt["strategy_return"] = (bt["position"] * bt[target_col]) - bt["cost"]
    bt["buyhold_return"] = bt[target_col]

    bt = bt.set_index("Date")
    bt["equity_strategy"] = (1.0 + bt["strategy_return"]).cumprod()
    bt["equity_buyhold"] = (1.0 + bt["buyhold_return"]).cumprod()

    summary = BacktestSummary(
        total_return=float(bt["equity_strategy"].iloc[-1] - 1.0),
        cagr=cagr(bt["equity_strategy"]),
        sharpe=sharpe_ratio(bt["strategy_return"]),
        max_drawdown=max_drawdown(bt["equity_strategy"]),
    )
    return bt, summary


def save_backtest_report(
    bt: pd.DataFrame,
    summary: BacktestSummary,
    out_dir: Path,
    prefix: str,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / f"{prefix}_equity.png"
    csv_path = out_dir / f"{prefix}_backtest.csv"
    json_path = out_dir / f"{prefix}_backtest_summary.json"

    bt.reset_index().to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(bt.index, bt["equity_strategy"], label="Strategy")
    plt.plot(bt.index, bt["equity_buyhold"], label="Buy & Hold", alpha=0.7)
    plt.title("Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Equity (Start = 1.0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()

    import json

    json_path.write_text(json.dumps(asdict(summary), indent=2, sort_keys=True), encoding="utf-8")

    return {"plot": plot_path, "csv": csv_path, "summary": json_path}

