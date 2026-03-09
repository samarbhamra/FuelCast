"""XGBoost forecaster with time-series features."""
import numpy as np
import pandas as pd
import xgboost as xgb

from ..features.build import build_features, prepare_ts_for_ml


class XGBoostForecaster:
    """Multi-step ahead forecasting via recursive XGBoost (one model, roll forward)."""

    def __init__(self, **kwargs):
        self.params = kwargs
        self.model_ = None
        self.feature_cols_ = None
        self.last_values_ = None  # for recursive inputs
        self.last_index_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit XGBoost on feature matrix X and target y."""
        self.model_ = xgb.XGBRegressor(**self.params)
        self.model_.fit(X, y)
        self.feature_cols_ = list(X.columns)
        return self

    def predict(self, horizon: int, X_future=None) -> np.ndarray:
        """
        If X_future is provided (full feature matrix for future dates), use it.
        Otherwise do recursive forecast using last known row and lag/rolling logic.
        """
        if self.model_ is None:
            raise ValueError("Model not fitted")
        if X_future is not None and len(X_future) >= horizon:
            preds = self.model_.predict(X_future.iloc[:horizon])
            return np.asarray(preds)
        # Recursive: we need initial X from training - use last row and roll
        if X_future is None and hasattr(self, "_last_X") and self._last_X is not None:
            return self._recursive_forecast(horizon)
        return np.full(horizon, np.nan)

    def set_last_X(self, X_last: pd.DataFrame):
        """Set last feature row for recursive forecasting."""
        self._last_X = X_last

    def _recursive_forecast(self, horizon: int) -> np.ndarray:
        """Simple recursive: use last row and shift lags (approximate)."""
        out = []
        row = self._last_X.copy()
        last_price = row.get("price", row.get("lag_1", np.nan))
        for _ in range(horizon):
            pred = self.model_.predict(row[self.feature_cols_].ffill().iloc[:1])[0]
            out.append(pred)
            # Update lags: shift and insert pred
            for c in row.index:
                if c.startswith("lag_"):
                    lag = int(c.split("_")[1])
                    if lag == 1:
                        row[c] = pred
                    # other lags could be shifted in full impl
            row["price"] = pred
            if "lag_1" in row.index:
                row["lag_1"] = pred
        return np.array(out)


def train_xgboost_on_series(series: pd.Series, **xgb_kw):
    """Build features from series, train XGBoost, return forecaster and feature DataFrame."""
    from ..features.build import build_features, prepare_ts_for_ml
    df = build_features(series)
    X, y, cols = prepare_ts_for_ml(df)
    forecaster = XGBoostForecaster(**xgb_kw)
    forecaster.fit(X, y)
    forecaster._last_X = df.iloc[[-1]]
    return forecaster, df
