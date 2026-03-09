"""Time-series feature engineering: lagged, rolling-window, and seasonal features."""
import pandas as pd
import numpy as np

import config


def build_features(
    series: pd.Series,
    lag_days=None,
    rolling_windows=None,
    include_seasonal=True,
) -> pd.DataFrame:
    """
    Build feature matrix for one location's price series.
    - Lagged features: price at t-1, t-7, t-14, t-30
    - Rolling-window: mean, std over 7, 14, 30 days
    - Seasonal: day_of_week, month, day_of_year (cyclical)
    """
    lag_days = lag_days or config.DEFAULT_LAG_DAYS
    rolling_windows = rolling_windows or config.DEFAULT_ROLLING_WINDOWS

    df = pd.DataFrame(index=series.index)
    df["price"] = series

    # Lagged features
    for lag in lag_days:
        df[f"lag_{lag}"] = series.shift(lag)

    # Rolling-window features
    for w in rolling_windows:
        df[f"rolling_mean_{w}"] = series.shift(1).rolling(window=w, min_periods=1).mean()
        df[f"rolling_std_{w}"] = series.shift(1).rolling(window=w, min_periods=1).std()

    # Seasonal (cyclical encoding)
    if include_seasonal:
        dt = series.index
        if hasattr(dt, "dayofweek"):
            dow = dt.dayofweek
        else:
            dow = pd.to_datetime(dt).dayofweek
        df["day_of_week_sin"] = np.sin(2 * np.pi * dow / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * dow / 7)
        if hasattr(dt, "month"):
            mo = dt.month
        else:
            mo = pd.to_datetime(dt).month
        df["month_sin"] = np.sin(2 * np.pi * mo / 12)
        df["month_cos"] = np.cos(2 * np.pi * mo / 12)
        if hasattr(dt, "dayofyear"):
            doy = dt.dayofyear
        else:
            doy = pd.to_datetime(dt).dayofyear
        df["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365.25)

    return df


def prepare_ts_for_ml(df: pd.DataFrame, target_col="price", drop_na=True):
    """Return X, y and feature names from built feature DataFrame."""
    y = df[target_col]
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]
    if drop_na:
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X.loc[mask]
        y = y.loc[mask]
    return X, y, feature_cols
