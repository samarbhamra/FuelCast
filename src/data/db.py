"""PostgreSQL connection and schema for FuelCast."""
import sqlalchemy
from sqlalchemy import text

import config

_engine = None


def get_engine():
    """Create or return SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = sqlalchemy.create_engine(config.DATABASE_URL)
    return _engine


def get_connection():
    """Return a connection (for raw SQL)."""
    return get_engine().connect()


def init_schema(engine=None):
    """Create tables: locations, fuel_prices."""
    engine = engine or get_engine()
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS locations (
                location_id VARCHAR(32) PRIMARY KEY,
                region_name VARCHAR(128) NOT NULL,
                state_code VARCHAR(8),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS fuel_prices (
                id SERIAL PRIMARY KEY,
                location_id VARCHAR(32) NOT NULL REFERENCES locations(location_id),
                date DATE NOT NULL,
                price_per_gallon NUMERIC(10, 4) NOT NULL,
                UNIQUE(location_id, date)
            );
            CREATE INDEX IF NOT EXISTS idx_fuel_prices_location_date
            ON fuel_prices(location_id, date);
        """))
        conn.commit()


def _parse_db_url(url):
    """Parse DATABASE_URL for psycopg2 (no SQLAlchemy)."""
    # postgresql://user:pass@host:port/dbname
    if url.startswith("postgresql://"):
        return url
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql://", 1)
    return url
