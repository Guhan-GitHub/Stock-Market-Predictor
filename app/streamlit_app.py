from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stock_predictor.config import paths
from stock_predictor.data.fetch_yahoo import fetch_yahoo_ohlcv, load_raw_csv, latest_cached_raw
from stock_predictor.data.features import make_features, train_test_split_time
from stock_predictor.eval.backtest import run_long_cash_backtest
from stock_predictor.io import ModelArtifact, load_joblib, save_artifact_json, save_joblib, try_load_latest_model
from stock_predictor.models.baseline import FitResult, fit_regressor, predict as model_predict, regression_metrics
from stock_predictor.users import authenticate, get_user, register_user, users_db_path, validate_registration


st.set_page_config(page_title="AI Stock Predictor", layout="wide")
st.title("AI Stock Market Predictor")
st.caption("Technical-indicator features + ML model to predict next-day return.")

def _parse_tickers(text: str) -> list[str]:
    normalized = text.replace(",", " ")
    tickers = [t.strip().upper().replace(" ", "") for t in normalized.split() if t.strip()]
    seen: set[str] = set()
    out: list[str] = []
    for t in tickers:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out or ["AAPL"]


def _date_str(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _plot_equity(bt: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity_strategy"], name="Strategy"))
    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity_buyhold"], name="Buy & Hold"))
    fig.update_layout(
        title={
            "text": f"Equity Curve — {ticker.upper()}",
            "font": {"size": 26},
        },
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h"),
    )
    return fig


def _plot_price(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Adj Close"], name="Adj Close"))
    fig.update_layout(
        title={
            "text": f"Adjusted Close — {ticker.upper()}",
            "font": {"size": 26},
        },
        height=360,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def _ensure_auth_state() -> None:
    st.session_state.setdefault("auth_user", None)


def _logout() -> None:
    st.session_state["auth_user"] = None


def _auth_gate() -> bool:
    """
    Returns True if user is authenticated; otherwise renders login/register UI and returns False.
    """
    _ensure_auth_state()
    if st.session_state.get("auth_user"):
        return True

    st.subheader("Login")
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", value="")
            password = st.text_input("Password", value="", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            ok, msg = authenticate(username, password)
            if ok:
                st.session_state["auth_user"] = username.strip()
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with tab_register:
        with st.form("register_form", clear_on_submit=False):
            username = st.text_input("New username", value="")
            email = st.text_input("Email", value="")
            password = st.text_input("New password", value="", type="password")
            password2 = st.text_input("Confirm password", value="", type="password")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            err = validate_registration(username, email, password, password2)
            if err:
                st.error(err)
            else:
                ok, msg = register_user(username, email, password)
                if ok:
                    st.success(msg)
                    st.info("You can now login with your username and password.")
                else:
                    st.error(msg)

    st.caption(f"User database file: `{users_db_path()}` (passwords are stored as hashes).")
    return False


if not _auth_gate():
    st.stop()


top_left, top_right = st.columns([1, 0.2])
with top_left:
    user = st.session_state.get("auth_user")
    if user:
        st.markdown(f"**Logged in as:** `{user}`")
with top_right:
    if st.session_state.get("auth_user") and st.button("Logout", key="logout_top", use_container_width=True):
        _logout()
        st.rerun()


with st.sidebar:
    st.header("Controls")
    tickers_text = st.text_input("Tickers (comma-separated)", value="AAPL")
    tickers = _parse_tickers(tickers_text)
    active_ticker = st.selectbox("Active ticker (charts)", options=tickers, index=0)
    start = st.date_input("Start date", value=date(2016, 1, 1))
    end = st.date_input("End date", value=date.today())
    model_type = st.selectbox("Model", options=["hgb", "rf", "ridge"], index=0)
    train_ratio = st.slider("Train ratio", min_value=0.6, max_value=0.9, value=0.8, step=0.05)
    threshold = st.slider("Backtest threshold", min_value=-0.01, max_value=0.01, value=0.0, step=0.001)
    cost_bps = st.slider("Transaction cost (bps)", min_value=0.0, max_value=20.0, value=0.0, step=1.0)

    col_a, col_b = st.columns(2)
    do_train = col_a.button("Fetch & Train (all)", use_container_width=True)
    do_load = col_b.button("Load latest model", use_container_width=True)


p = paths()


def _train_flow(ticker: str) -> tuple[FitResult, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        r = fetch_yahoo_ohlcv(
            p.data_raw,
            ticker=ticker,
            start=_date_str(start),
            end=_date_str(end),
            interval="1d",
            force=False,
        )
        raw_path = r.path
    except RuntimeError as exc:
        cached = latest_cached_raw(p.data_raw, ticker)
        if cached is None:
            raise RuntimeError(
                f"Could not download data for {ticker}: {exc}. "
                "Check your internet connection or try a shorter date range."
            ) from exc
        st.warning(
            f"Using cached data file {cached} for {ticker} "
            f"because live download failed ({exc})."
        )
        raw_path = cached

    raw_df = load_raw_csv(raw_path)
    ds = make_features(raw_df)
    df_train, df_test = train_test_split_time(ds.df, train_ratio=float(train_ratio))
    fit = fit_regressor(df_train, ds.feature_cols, ds.target_col, model_type=model_type)  # type: ignore[arg-type]
    y_pred = model_predict(fit.model, df_test, ds.feature_cols)
    metrics = regression_metrics(df_test[ds.target_col].values, y_pred)
    return fit, metrics, df_train, df_test, raw_df


def _save_model(ticker: str, fit: FitResult, metrics: dict, df_train: pd.DataFrame, df_test: pd.DataFrame) -> Path:
    ts = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")
    model_path = p.models / f"{ticker.upper()}_{fit.model_type}_{ts}.joblib"
    save_joblib(model_path, fit)
    artifact = ModelArtifact(
        model_type=fit.model_type,
        ticker=ticker.upper(),
        start=_date_str(start),
        end=_date_str(end),
        features=fit.feature_cols,
        target=fit.target_col,
        created_at_utc=pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        train_rows=len(df_train),
        test_rows=len(df_test),
        metrics=metrics,
    )
    save_artifact_json(model_path.with_suffix(".artifact.json"), artifact)
    return model_path


model_paths: dict[str, Path] = {}

if do_load:
    for t in tickers:
        latest = try_load_latest_model(p.models, t)
        if latest is None:
            st.warning(f"No saved model found for {t} in models/. Train first.")
        else:
            model_paths[t] = latest
    if model_paths:
        st.success(f"Loaded latest models: {', '.join([p.name for p in model_paths.values()])}")

if do_train:
    with st.spinner("Fetching data and training model..."):
        for t in tickers:
            fit, metrics, df_train, df_test, _ = _train_flow(t)
            model_paths[t] = _save_model(t, fit, metrics, df_train, df_test)
    st.success(f"Trained and saved models for: {', '.join(model_paths.keys())}")


col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Price (Adjusted Close)")
    try:
        raw_cached = fetch_yahoo_ohlcv(
            p.data_raw, ticker=active_ticker, start=_date_str(start), end=_date_str(end), interval="1d"
        )
        raw_path = raw_cached.path
    except RuntimeError as exc:
        cached = latest_cached_raw(p.data_raw, active_ticker)
        if cached is None:
            st.error(
                f"Could not download data for {active_ticker}: {exc}. "
                "Check your internet connection or adjust the date range."
            )
            raw_df = pd.DataFrame(columns=["Date", "Adj Close"])
        else:
            st.warning(
                f"Using cached data file {cached} for {active_ticker} "
                f"because live download failed ({exc})."
            )
            raw_path = cached
            raw_df = load_raw_csv(raw_path)
    else:
        raw_df = load_raw_csv(raw_path)

    if not raw_df.empty:
        st.plotly_chart(_plot_price(raw_df, active_ticker), use_container_width=True)
        st.dataframe(raw_df.tail(15), use_container_width=True)

with col2:
    st.subheader("Model status")
    mp_active = model_paths.get(active_ticker) or try_load_latest_model(p.models, active_ticker)
    if mp_active is None:
        st.info("Train a model or load the latest one.")
    else:
        st.write({"active_model_file": mp_active.name})
        artifact_path = mp_active.with_suffix(".artifact.json")
        if artifact_path.exists():
            st.json(artifact_path.read_text(encoding="utf-8"))

    st.subheader("Latest prediction")
    if mp_active is not None:
        fit_loaded: FitResult = load_joblib(mp_active)
        ds_live = make_features(raw_df)
        if len(ds_live.df) == 0:
            st.warning("Not enough history to compute indicators for prediction.")
        else:
            last = ds_live.df.iloc[[-1]].copy()
            pred = float(model_predict(fit_loaded.model, last, fit_loaded.feature_cols)[0])
            st.metric("Predicted next-day return", value=f"{pred:.6f}", delta="UP" if pred > 0 else "DOWN")


st.subheader("Backtest (long/cash)")
if mp_active is None:
    st.info("Train/load a model to run the backtest.")
else:
    fit_loaded: FitResult = load_joblib(mp_active)
    ds = make_features(raw_df)
    # Show out-of-sample backtest on the "test" split for a more honest demo.
    _, df_bt = train_test_split_time(ds.df, train_ratio=float(train_ratio))
    df_bt = df_bt.copy()
    df_bt["pred_return_1d"] = model_predict(fit_loaded.model, df_bt, fit_loaded.feature_cols)
    bt, summary = run_long_cash_backtest(
        df_bt,
        pred_col="pred_return_1d",
        target_col=fit_loaded.target_col,
        threshold=float(threshold),
        transaction_cost_bps=float(cost_bps),
    )

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("Total return", f"{summary.total_return:.2%}")
    mcol2.metric("CAGR", f"{summary.cagr:.2%}" if summary.cagr == summary.cagr else "n/a")
    mcol3.metric("Sharpe", f"{summary.sharpe:.2f}" if summary.sharpe == summary.sharpe else "n/a")
    mcol4.metric("Max drawdown", f"{summary.max_drawdown:.2%}")
    st.plotly_chart(_plot_equity(bt, active_ticker), use_container_width=True)
    st.dataframe(bt.tail(20), use_container_width=True)

