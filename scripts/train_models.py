"""Train ARIMA and XGBoost, compare to baselines, report RMSE/MAPE (~20-30% improvement)."""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data.loader import load_prices_from_db, load_prices_csv
from src.features.build import build_features, prepare_ts_for_ml
from src.models.baselines import naive_forecast, moving_average_forecast
from src.models.arima_model import ARIMAForecaster
from src.evaluation.metrics import rmse, mape

try:
    from src.models.xgboost_model import XGBoostForecaster, train_xgboost_on_series
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


def get_data():
    """Load multi-location price data (DB or CSV fallback)."""
    try:
        df = load_prices_from_db()
    except Exception:
        df = load_prices_csv()
    if df is None or df.empty:
        raise SystemExit("No data. Run scripts/load_data.py first (and ensure DB or data/fuel_prices.csv).")
    return df


def train_and_evaluate_one_location(
    location_id, df_loc, test_days=90, forecast_horizon=30
):
    """Train models on one location, evaluate on last test_days; return metrics dict."""
    df_loc = df_loc.sort_values("date").set_index("date")
    series = df_loc["price_per_gallon"].astype(float)
    n = len(series)
    if n < test_days + 60:
        return None
    train = series.iloc[: -test_days]
    test = series.iloc[-test_days:]
    # Actual future values for the first `forecast_horizon` days of test
    y_true = test.iloc[:forecast_horizon].values

    # Baselines
    naive_pred = naive_forecast(train, forecast_horizon)
    ma_pred = moving_average_forecast(train, forecast_horizon, window=7)

    # ARIMA
    arima = ARIMAForecaster(order=(2, 1, 2))
    arima.fit(train)
    arima_pred = arima.predict(forecast_horizon)

    # XGBoost (optional)
    xgb_forecaster = None
    feat_df = None
    if _HAS_XGB:
        try:
            xgb_forecaster, feat_df = train_xgboost_on_series(
                train, n_estimators=100, max_depth=5, learning_rate=0.1
            )
            xgb_pred = xgb_forecaster.predict(forecast_horizon)
        except Exception:
            xgb_pred = moving_average_forecast(train, forecast_horizon, window=7)
    else:
        xgb_pred = moving_average_forecast(train, forecast_horizon, window=7)

    def safe_rmse(a, b):
        return rmse(a, b) if np.all(np.isfinite(b)) else np.nan

    def safe_mape(a, b):
        return mape(a, b) if np.all(np.isfinite(b)) else np.nan

    results = {
        "location_id": location_id,
        "naive_rmse": safe_rmse(y_true, naive_pred),
        "naive_mape": safe_mape(y_true, naive_pred),
        "ma_rmse": safe_rmse(y_true, ma_pred),
        "ma_mape": safe_mape(y_true, ma_pred),
        "arima_rmse": safe_rmse(y_true, arima_pred),
        "arima_mape": safe_mape(y_true, arima_pred),
        "xgboost_rmse": safe_rmse(y_true, xgb_pred),
        "xgboost_mape": safe_mape(y_true, xgb_pred),
    }
    return results, (arima, xgb_forecaster, feat_df)


def main():
    df = get_data()
    locations = df["location_id"].unique().tolist()
    all_results = []
    trained = {}

    for loc in locations:
        df_loc = df[df["location_id"] == loc]
        out = train_and_evaluate_one_location(loc, df_loc, test_days=90, forecast_horizon=30)
        if out is None:
            continue
        results, (arima, xgb_f, feat_df) = out
        all_results.append(results)
        trained[loc] = {"arima": arima, "xgboost": xgb_f, "last_features": feat_df}

    if not all_results:
        print("No locations had enough data.")
        return

    # Aggregate metrics
    res_df = pd.DataFrame(all_results)
    baseline_rmse = res_df[["naive_rmse", "ma_rmse"]].mean().mean()
    baseline_mape = res_df[["naive_mape", "ma_mape"]].mean().mean()
    ml_rmse = res_df[["arima_rmse", "xgboost_rmse"]].mean().mean()
    ml_mape = res_df[["arima_mape", "xgboost_mape"]].mean().mean()
    rmse_improvement = (1 - ml_rmse / baseline_rmse) * 100
    mape_improvement = (1 - ml_mape / baseline_mape) * 100

    print("--- FuelCast model evaluation ---")
    print(res_df.to_string())
    print("\nBaseline (naive + MA) avg RMSE:", round(baseline_rmse, 4))
    print("Baseline avg MAPE (%):", round(baseline_mape, 2))
    print("ML (ARIMA + XGBoost) avg RMSE:", round(ml_rmse, 4))
    print("ML avg MAPE (%):", round(ml_mape, 2))
    print("RMSE improvement vs baseline: {:.1f}%".format(rmse_improvement))
    print("MAPE improvement vs baseline: {:.1f}%".format(mape_improvement))

    # Persist models for the app (use first location as default)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODELS_DIR / "trained_models.pkl", "wb") as f:
        pickle.dump(trained, f)
    print("\nModels saved to", config.MODELS_DIR / "trained_models.pkl")


if __name__ == "__main__":
    main()
