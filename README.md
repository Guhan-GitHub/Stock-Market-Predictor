# AI Stock Market Predictor (Final Year Project)

An end-to-end **AI/ML stock market prediction** project that downloads historical price data, engineers technical-indicator features, trains a time-series aware model, evaluates it, runs a simple backtest, and provides a small **Streamlit UI** for interactive predictions.

> Disclaimer: This project is for academic purposes only and is **not financial advice**.

## What you get

- **Data pipeline**: Yahoo Finance download (OHLCV) with local caching in `data/raw/`
- **Feature engineering**: returns, moving averages, RSI, MACD, volatility, volume z-score
- **Model**: baseline ML regression model to predict **next-day return** (with directional accuracy reported)
- **Evaluation**: MAE/RMSE/R² + directional metrics
- **Backtest**: long/cash strategy driven by predicted return
- **UI**: Streamlit app to run predictions and visualize results
- **Documentation**: final-year ready docs in `docs/` (architecture, methodology, report template, user manual)

## Quickstart (Windows / PowerShell)

### 1) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Fetch data, train, backtest, predict

Use the helper script (sets `PYTHONPATH=src` for you):

```powershell
.\run.ps1 fetch --ticker AAPL --start 2016-01-01 --end 2025-12-31
.\run.ps1 train --ticker AAPL --start 2016-01-01 --end 2025-12-31 --model hgb
.\run.ps1 backtest --ticker AAPL --start 2019-01-01 --end 2025-12-31 --period test
.\run.ps1 predict --ticker AAPL
```

Multiple tickers (repeat `--ticker` or comma-separated):

```powershell
.\run.ps1 fetch --ticker AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA,META,JPM,XOM,JNJ --start 2018-01-01 --end 2025-12-31
.\run.ps1 train --ticker AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA,META,JPM,XOM,JNJ --start 2018-01-01 --end 2025-12-31 --model hgb
.\run.ps1 backtest --ticker AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA,META,JPM,XOM,JNJ --start 2019-01-01 --end 2025-12-31 --period test
.\run.ps1 predict --ticker AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA,META,JPM,XOM,JNJ
```

Artifacts are saved to:
- `data/raw/` and `data/processed/`
- `models/` (trained model + metadata)
- `reports/` (metrics JSON + plots)

### 3) Run the Streamlit UI

```powershell
.\run.ps1 app
```

### 4) Login / Register

When you open the Streamlit app, you’ll first see a **Login** / **Register** screen.

- **Register** a new user with username + email + password (validation included).
- **Login** to access the predictor UI.
- User records are stored locally at `data/users.json`.
- Passwords are stored as **bcrypt hashes** (not plaintext).

## Project structure

```
.
├─ app/
│  └─ streamlit_app.py
├─ data/
│  ├─ raw/
│  └─ processed/
├─ docs/
│  ├─ ARCHITECTURE.md
│  ├─ METHODOLOGY.md
│  ├─ REPORT_TEMPLATE.md
│  └─ USER_MANUAL.md
├─ models/
├─ reports/
├─ src/
│  └─ stock_predictor/
│     ├─ cli.py
│     ├─ config.py
│     ├─ io.py
│     ├─ users.py
│     ├─ data/
│     │  ├─ fetch_yahoo.py
│     │  └─ features.py
│     ├─ models/
│     │  └─ baseline.py
│     └─ eval/
│        ├─ metrics.py
│        └─ backtest.py
├─ requirements.txt
└─ run.ps1
```

## Notes (important)

- **Prediction target**: next-day return \(r_{t+1}\). This is a common academic framing; predicting exact prices is often misleading.
- **Time-series split**: the training script uses chronological splits (no leakage).
- **Limitations**: technical indicators alone are not enough for reliable forecasting; see `docs/METHODOLOGY.md`.

