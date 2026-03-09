from .baselines import naive_forecast, moving_average_forecast
from .arima_model import ARIMAForecaster

try:
    from .xgboost_model import XGBoostForecaster
    __all__ = [
        "naive_forecast",
        "moving_average_forecast",
        "ARIMAForecaster",
        "XGBoostForecaster",
    ]
except Exception:
    XGBoostForecaster = None
    __all__ = [
        "naive_forecast",
        "moving_average_forecast",
        "ARIMAForecaster",
    ]
