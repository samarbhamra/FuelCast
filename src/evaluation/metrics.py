"""Evaluation metrics: RMSE and MAPE."""
import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon=1e-8) -> float:
    """Mean absolute percentage error (as decimal; multiply by 100 for %)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs((y_t - y_p) / (y_t + epsilon))) * 100
