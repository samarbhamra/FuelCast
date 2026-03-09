"""ARIMA forecaster using statsmodels."""
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


class ARIMAForecaster:
    """Fit ARIMA and produce multi-step forecasts."""

    def __init__(self, order=(2, 1, 2), seasonal_order=(0, 0, 0, 0)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_ = None
        self.fitted_ = None

    def fit(self, y: pd.Series):
        """Fit ARIMA on series y."""
        self.model_ = ARIMA(y.astype(float), order=self.order, seasonal_order=self.seasonal_order)
        self.fitted_ = self.model_.fit()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        """Return forecast for next horizon steps."""
        if self.fitted_ is None:
            raise ValueError("Model not fitted")
        f = self.fitted_.forecast(steps=horizon)
        return np.asarray(f)
