"""Naive and simple moving-average baselines for comparison."""
import numpy as np
import pandas as pd


def naive_forecast(series: pd.Series, horizon: int) -> np.ndarray:
    """Forecast: repeat last observed value for horizon steps."""
    last = series.iloc[-1]
    return np.full(horizon, last)


def moving_average_forecast(series: pd.Series, horizon: int, window: int = 7) -> np.ndarray:
    """Forecast: repeat last window's mean for horizon steps."""
    mean = series.iloc[-window:].mean()
    return np.full(horizon, mean)
