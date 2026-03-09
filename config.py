"""FuelCast configuration and database connection."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Database
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5432/fuelcast")

# EIA API (optional)
EIA_API_KEY = os.getenv("EIA_API_KEY", "")

# Model defaults
DEFAULT_FORECAST_HORIZONS = [7, 14, 30, 60]
DEFAULT_ROLLING_WINDOWS = [7, 14, 30]
DEFAULT_LAG_DAYS = [1, 7, 14, 30]
