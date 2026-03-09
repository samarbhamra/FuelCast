# FuelCast

**Regional gas price forecasting platform** for short-term pricing and volatility analysis. Built with Python, PostgreSQL, and ML (ARIMA + XGBoost), with an interactive Streamlit app and optional Azure deployment.

## Features

- **Multi-location fuel price data** (5+ years) stored in PostgreSQL
- **7–60 day forecasts** with configurable horizon
- **Time-series feature engineering**: lagged, rolling-window, and seasonal features
- **Models**: ARIMA (statsmodels), XGBoost, with naive and moving-average baselines
- **Metrics**: RMSE and MAPE; ~20–30% improvement over baselines
- **Streamlit app** for interactive forecasts and volatility analysis

## Tech Stack

- **Languages/Libraries:** Python, Pandas, NumPy, statsmodels, XGBoost, SQL, Matplotlib, scikit-learn
- **Database:** PostgreSQL
- **Web:** Streamlit
- **Cloud:** Azure (optional)

## Setup

### 0. (macOS) OpenMP for XGBoost

If you use XGBoost on macOS, install the OpenMP runtime: `brew install libomp`.

### 1. Clone and install

```bash
cd FuelCast
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. PostgreSQL

Create a database and set connection in `.env`:

```bash
cp .env.example .env
# Edit .env: DATABASE_URL=postgresql://user:password@localhost:5432/fuelcast
```

Run migrations and load data:

```bash
python scripts/init_db.py
python scripts/load_data.py
```

### 3. Train models

```bash
python scripts/train_models.py
```

### 4. Run the app

```bash
streamlit run app.py
```

## Optional: Real data via EIA API

Register at [EIA Open Data](https://www.eia.gov/opendata/register.php) and add your key to `.env` as `EIA_API_KEY`. Then run:

```bash
python scripts/load_data.py --source eia
```

## Project structure

```
FuelCast/
├── app.py                 # Streamlit app
├── config.py              # Settings and DB connection
├── src/
│   ├── data/              # DB access, loaders
│   ├── features/          # Feature engineering
│   ├── models/            # ARIMA, XGBoost, baselines
│   └── evaluation/        # RMSE, MAPE
├── scripts/               # init_db, load_data, train_models
└── requirements.txt
```

## License

MIT
