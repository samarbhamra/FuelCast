"""Load fuel price data from PostgreSQL or CSV."""
import pandas as pd
from pathlib import Path

import config

try:
    from .db import get_engine
    from sqlalchemy import text
    _HAS_DB = True
except Exception:
    _HAS_DB = False


def load_prices_from_db(location_ids=None, start_date=None, end_date=None):
    """Load fuel_prices (and join locations) from PostgreSQL."""
    if not _HAS_DB:
        raise RuntimeError("Database not configured. Set DATABASE_URL or use load_prices_csv().")
    engine = get_engine()
    query = """
        SELECT fp.location_id, l.region_name, fp.date, fp.price_per_gallon
        FROM fuel_prices fp
        JOIN locations l ON fp.location_id = l.location_id
        WHERE 1=1
    """
    params = {}
    if location_ids:
        query += " AND fp.location_id = ANY(:location_ids)"
        params["location_ids"] = list(location_ids)
    if start_date:
        query += " AND fp.date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        query += " AND fp.date <= :end_date"
        params["end_date"] = end_date
    query += " ORDER BY fp.location_id, fp.date"
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn, params=params)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df


def load_prices_csv(csv_path=None):
    """Load prices from project data directory CSV (fallback/demo)."""
    path = Path(csv_path or config.DATA_DIR / "fuel_prices.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_available_locations(engine=None):
    """Return list of (location_id, region_name) from DB or CSV."""
    if _HAS_DB:
        try:
            engine = engine or get_engine()
            with engine.connect() as conn:
                result = conn.execute(text(
                    "SELECT location_id, region_name FROM locations ORDER BY region_name"
                ))
                return [(r[0], r[1]) for r in result]
        except Exception:
            pass
    df = load_prices_csv()
    if df is not None and not df.empty and "location_id" in df.columns:
        out = df[["location_id", "region_name"]].drop_duplicates()
        return list(out.itertuples(index=False, name=None))
    return []
