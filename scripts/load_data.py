"""Load or generate fuel price data into PostgreSQL."""
import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

try:
    from src.data.db import get_engine, init_schema
    from sqlalchemy import text
    _DB_AVAILABLE = True
except ImportError:
    _DB_AVAILABLE = False


# Multi-location regions (5+ years of daily data)
LOCATIONS = [
    ("US-GULF", "Gulf Coast", "TX"),
    ("US-MIDWEST", "Midwest", "IL"),
    ("US-WEST", "West Coast", "CA"),
    ("US-EAST", "East Coast", "NY"),
    ("US-ROCKY", "Rocky Mountain", "CO"),
]


def generate_synthetic_prices(years=6, seed=42):
    """Generate 5+ years of multi-location daily fuel prices (realistic trends + seasonality)."""
    np.random.seed(seed)
    start = datetime.now().date() - timedelta(days=365 * years)
    dates = pd.date_range(start, periods=365 * years, freq="D")
    base_prices = {"US-GULF": 2.65, "US-MIDWEST": 2.70, "US-WEST": 3.40, "US-EAST": 2.85, "US-ROCKY": 2.90}
    rows = []
    for loc_id, region, state in LOCATIONS:
        base = base_prices[loc_id]
        t = np.arange(len(dates))
        trend = 0.0001 * t + 0.02 * np.sin(2 * np.pi * t / 365)  # yearly cycle
        seasonal = 0.15 * np.sin(2 * np.pi * (dates.dayofyear.values - 80) / 365)
        noise = np.cumsum(np.random.randn(len(dates)) * 0.008)
        price = base + trend + seasonal + noise
        price = np.clip(price, 1.8, 5.5)
        for i, d in enumerate(dates):
            rows.append({"location_id": loc_id, "date": d.date(), "price_per_gallon": round(float(price[i]), 4)})
    return pd.DataFrame(rows)


def load_to_db(df_locations, df_prices, engine=None):
    """Insert locations and fuel_prices into PostgreSQL."""
    if not _DB_AVAILABLE:
        raise RuntimeError("Database support requires sqlalchemy. pip install sqlalchemy psycopg2-binary")
    engine = engine or get_engine()
    with engine.connect() as conn:
        for _, r in df_locations.iterrows():
            conn.execute(
                text("""
                    INSERT INTO locations (location_id, region_name, state_code)
                    VALUES (:lid, :name, :state)
                    ON CONFLICT (location_id) DO NOTHING
                """),
                {"lid": r["location_id"], "name": r["region_name"], "state": r["state_code"]}
            )
        conn.commit()
        # Batch insert prices
        for _, r in df_prices.iterrows():
            conn.execute(
                text("""
                    INSERT INTO fuel_prices (location_id, date, price_per_gallon)
                    VALUES (:lid, :dt, :price)
                    ON CONFLICT (location_id, date) DO UPDATE SET price_per_gallon = EXCLUDED.price_per_gallon
                """),
                {"lid": r["location_id"], "dt": r["date"], "price": float(r["price_per_gallon"])}
            )
        conn.commit()
    print(f"Loaded {len(df_prices)} price records for {len(df_locations)} locations.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["synthetic", "eia"], default="synthetic",
                        help="Data source: synthetic (default) or eia (requires EIA_API_KEY)")
    parser.add_argument("--years", type=int, default=6, help="Years of data for synthetic")
    args = parser.parse_args()

    df_locations = pd.DataFrame(LOCATIONS, columns=["location_id", "region_name", "state_code"])

    if args.source == "eia" and config.EIA_API_KEY:
        # Placeholder: in production, call EIA API and map to our schema
        print("EIA loader not implemented in this repo; use --source synthetic or add EIA client.")
        df_prices = generate_synthetic_prices(years=args.years)
    else:
        df_prices = generate_synthetic_prices(years=args.years)

    # Save CSV fallback for environments without PostgreSQL
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_export = df_prices.merge(df_locations[["location_id", "region_name"]], on="location_id")
    df_export.to_csv(config.DATA_DIR / "fuel_prices.csv", index=False)
    print("Wrote data/fuel_prices.csv")

    if _DB_AVAILABLE:
        try:
            init_schema()
            load_to_db(df_locations, df_prices)
        except Exception as e:
            print("Database write failed (is PostgreSQL running?):", e)
            print("You can still use data/fuel_prices.csv for training and the app.")
    else:
        print("Skipping database (sqlalchemy not installed). Use data/fuel_prices.csv for training and the app.")
    print("Done.")


if __name__ == "__main__":
    main()
