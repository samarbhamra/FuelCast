"""Initialize PostgreSQL schema for FuelCast."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.db import init_schema, get_engine


def main():
    engine = get_engine()
    init_schema(engine)
    print("Schema initialized: locations, fuel_prices")


if __name__ == "__main__":
    main()
