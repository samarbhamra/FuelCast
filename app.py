"""
FuelCast – Regional gas price forecasting.
Streamlit app: 7–60 day forecasts and short-term volatility analysis.
"""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data.loader import load_prices_from_db, load_prices_csv, get_available_locations
from src.features.build import build_features
from src.models.baselines import naive_forecast, moving_average_forecast
from src.models.arima_model import ARIMAForecaster

try:
    from src.models.xgboost_model import train_xgboost_on_series
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

st.set_page_config(page_title="FuelCast", page_icon="⛽", layout="wide")

# ---- Data loading ----
@st.cache_data
def load_data():
    try:
        return load_prices_from_db()
    except Exception:
        return load_prices_csv()

@st.cache_resource
def get_locations():
    return get_available_locations()


def load_trained_models():
    path = config.MODELS_DIR / "trained_models.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    st.title("⛽ FuelCast")
    st.caption("Regional gas price forecasting · 7–60 day horizons · Short-term volatility analysis")

    df = load_data()
    if df is None or df.empty:
        st.error("No data found. Run: `python scripts/load_data.py` (and optionally init DB).")
        st.stop()

    locations = get_locations()
    if not locations:
        locations = df[["location_id", "region_name"]].drop_duplicates()
        locations = list(locations.itertuples(index=False, name=None))

    loc_options = {r[1]: r[0] for r in locations}
    selected_region = st.sidebar.selectbox("Region", list(loc_options.keys()), index=0)
    location_id = loc_options[selected_region]

    horizon = st.sidebar.slider("Forecast horizon (days)", 7, 60, 30, 7)
    show_volatility = st.sidebar.checkbox("Volatility analysis", True)

    df_loc = df[df["location_id"] == location_id].sort_values("date")
    df_loc = df_loc.set_index(pd.to_datetime(df_loc["date"])).drop(columns=["date"], errors="ignore")
    series = df_loc["price_per_gallon"].astype(float)

    # ---- Forecasts ----
    trained = load_trained_models()
    if trained and location_id in trained:
        try:
            arima = trained[location_id]["arima"]
            arima_pred = arima.predict(horizon)
        except Exception:
            arima_pred = naive_forecast(series, horizon)
        xgb_f = trained[location_id].get("xgboost") if trained else None
        if _HAS_XGB and xgb_f is not None:
            try:
                xgb_pred = xgb_f.predict(horizon)
            except Exception:
                xgb_pred = moving_average_forecast(series, horizon, window=7)
        else:
            xgb_pred = moving_average_forecast(series, horizon, window=7)
    else:
        # On-the-fly fit (short horizon for speed)
        try:
            arima = ARIMAForecaster(order=(2, 1, 2))
            arima.fit(series)
            arima_pred = arima.predict(horizon)
        except Exception:
            arima_pred = naive_forecast(series, horizon)
        if _HAS_XGB:
            try:
                xgb_f, _ = train_xgboost_on_series(series, n_estimators=80, max_depth=4)
                xgb_pred = xgb_f.predict(horizon)
            except Exception:
                xgb_pred = naive_forecast(series, horizon)
        else:
            xgb_pred = moving_average_forecast(series, horizon, window=7)

    naive_pred = naive_forecast(series, horizon)
    ma_pred = moving_average_forecast(series, horizon, window=7)

    last_date = series.index[-1]
    future_dates = pd.date_range(last_date, periods=horizon + 1, freq="D")[1:]

    # ---- Forecast plot ----
    fig = go.Figure()
    hist = series.iloc[-90:]
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Historical", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=future_dates, y=arima_pred, name="ARIMA", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=future_dates, y=xgb_pred, name="XGBoost", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=future_dates, y=naive_pred, name="Naive", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=future_dates, y=ma_pred, name="MA(7)", line=dict(dash="dot")))
    fig.update_layout(
        title=f"Forecast: {selected_region} ({horizon}-day)",
        xaxis_title="Date",
        yaxis_title="Price ($/gallon)",
        hovermode="x unified",
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("ARIMA (end)", f"${arima_pred[-1]:.2f}/gal", f"{(arima_pred[-1] - series.iloc[-1]):.2f}")
    with col2:
        st.metric("XGBoost (end)", f"${xgb_pred[-1]:.2f}/gal", f"{(xgb_pred[-1] - series.iloc[-1]):.2f}")
    with col3:
        st.metric("Current", f"${series.iloc[-1]:.2f}/gal", "—")

    # ---- Volatility ----
    if show_volatility:
        st.subheader("Short-term volatility")
        roll_7 = series.rolling(7).std()
        roll_30 = series.rolling(30).std()
        vol_df = pd.DataFrame({
            "7-day rolling std": roll_7,
            "30-day rolling std": roll_30,
        }).dropna()
        if not vol_df.empty:
            fig_vol = px.line(vol_df, x=vol_df.index, y=vol_df.columns, title="Price volatility (rolling std)")
            fig_vol.update_layout(height=280, yaxis_title="Std ($/gallon)")
            st.plotly_chart(fig_vol, use_container_width=True)
        st.caption("Higher rolling standard deviation indicates greater short-term price volatility.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Tech:** Python · Pandas · statsmodels · XGBoost · PostgreSQL · Streamlit")


if __name__ == "__main__":
    main()
