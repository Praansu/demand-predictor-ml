# Parking Demand Predictor

[![CI](https://img.shields.io/github/actions/workflow/status/Praansu/demand-predictor-ml/ci.yml?style=flat-square)](https://github.com/Praansu/demand-predictor-ml/actions)
[![License](https://img.shields.io/badge/License-MIT-1F2328?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-1F2328?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-1F2328?style=flat-square)](https://xgboost.readthedocs.io)

A machine learning project that predicts parking occupancy based on historical data and time-based features. Built to understand how well simple models can forecast parking demand and where they fall short.

## What This Does

Takes historical parking occupancy data (hourly, with timestamps) and predicts future occupancy using three models:
- **Linear Regression:** baseline, interpretable
- **Random Forest:** captures non-linear patterns
- **XGBoost:** gradient boosting for best performance

Evaluates with MAE, RMSE, and R². Visualizes predictions vs actuals.

## Why I Built This

Wanted to understand: *Can we actually predict parking demand well enough to be useful?* Turns out — yes for general patterns, no for special events. The model learns daily/weekly cycles easily but fails on holidays, concerts, weather spikes. That's the interesting part.

## Quick Start

```bash
# 1. Install deps
pip install -r requirements.txt

# 2. Generate sample data (or use your own CSV)
python src/generate_data.py --days 365 --output data/parking.csv

# 3. Run EDA notebook
jupyter notebook notebooks/01_eda.ipynb

# 4. Train models
python src/train.py --data data/parking.csv --models all

# 5. Evaluate
python src/evaluate.py --model models/xgb_model.pkl --data data/parking.csv
```

## Project Structure

```
demand-predictor-ml/
├── data/                 # CSV data (generated or your own)
├── models/               # Saved model pickles
├── notebooks/
│   └── 01_eda.ipynb     # Exploratory data analysis
├── src/
│   ├── generate_data.py  # Synthetic data generator
│   ├── preprocess.py     # Feature engineering
│   ├── train.py          # Model training
│   └── evaluate.py       # Evaluation + plots
├── requirements.txt
└── README.md
```

## What I Learned

- **Feature engineering matters more than model choice.** Hour-of-day, day-of-week, is-weekend, is-holiday — these 4 features get you 80% of the way there.
- **Random Forest ≈ XGBoost** for this problem. Linear regression is surprisingly decent (R² 0.90 in the Dec 2026 rerun) because the signal is mostly periodic.
- **Special events break everything.** A concert or holiday spikes occupancy 3x — the model has no way to know unless you feed it event data.
- **MAE is more interpretable than RMSE.** "Off by about 13 cars on average" means more to stakeholders than "RMSE 16.4".
- **Perfect scores mean leakage, not genius.** The first rerun had linear regression at MAE 0.00 because rolling features included the current hour. Always ask what the features could legally know at prediction time.

## Model Performance (synthetic 1-year data, re-run Dec 2026)

Chronological 80/20 split (8,592 samples after lag features, generator
seed 42). An earlier version of this table came from a run where the
rolling features accidentally included the current hour's occupancy, so
the linear model scored a suspicious perfect 0.00 MAE. The rolling
features now shift by one hour first; these are the honest numbers after
that fix.

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 15.80 | 20.32 | 0.90 |
| Random Forest | 12.94 | 16.52 | 0.94 |
| XGBoost | 12.90 | 16.38 | 0.94 |

![XGBoost predictions vs actual occupancy on the test split](docs/prediction_vs_actual.png)

*Your mileage will vary with real data — especially if you have event/weather features.*

## Tech Stack

- Python 3.10+
- pandas, numpy, scikit-learn, xgboost
- matplotlib, seaborn for viz
- joblib for model persistence

## Next Steps (If I Had More Time)

- [ ] Add weather API integration (OpenWeatherMap)
- [ ] Add event calendar scraping (Ticketmaster, local venues)
- [ ] Try Prophet or NeuralProphet for time-series specific modeling
- [ ] Build a simple FastAPI endpoint for real-time predictions
- [ ] Add drift detection for model monitoring

## License

MIT — use it, break it, improve it.