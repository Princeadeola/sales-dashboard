# Sales Dashboard with Predictive Forecasting

An end-to-end data science project: SQL data layer, exploratory analysis,
machine learning forecasting, and an interactive Streamlit web application.

![Dashboard](src/assets/dashboard.png)
![Dashboard](src/assets/dashboard2.png)

---

## What this is

A production-structured Python project built on the Superstore Sales dataset (~10,000 US retail orders, 2014–2017). It ingests raw CSV data into SQLite, engineers time-series features, trains and compares three regression models, and deploys the best model as a live interactive dashboard.

**Two sections in the app:**

- **Analytics dashboard** — sliceable by date range, region, and category. Shows revenue trends, regional breakdown, category share, and order-level profit scatter.
- **Forecast panel** — select any category/region combination and get a next-month revenue prediction with confidence bounds from the trained model.

---

## Results

| Model            | RMSE   | MAE    | R²     |
| ---------------- | ------ | ------ | ------ |
| Ridge Regression | 0.5733 | 0.4388 | 0.3859 |
| Random Forest    | 0.6746 | 0.5225 | 0.1498 |
| XGBoost          | 0.7010 | 0.5577 | 0.0818 |

Ridge Regression won. With only 429 training rows (monthly aggregates across 12 category/region groups), simpler models generalise better than complex ensemble methods. Metrics are on log-transformed revenue — RMSE of 0.57 in log space.

![Forecast](src/assets/forecast.png)

---

## Tech stack

Python 3.12 · Pandas · NumPy · SQLite · SQLAlchemy · scikit-learn · XGBoost · Streamlit · Plotly · Matplotlib · Seaborn · Jupyter

---

## Project structure

sales-dashboard/
├── data/ # Raw CSV and engineered feature matrix
├── db/ # SQLite database
├── models/ # Saved model, scaler, and metadata
├── notebooks/ # EDA notebook
├── src/
│ ├── ingest.py # CSV → SQLite
│ ├── features.py # Feature engineering pipeline
│ ├── train.py # Model training and evaluation
│ ├── db.py # SQL query layer
│ └── forecast.py # Inference — next-month prediction
└── app.py # Streamlit application

---

## Setup

**Requirements:** Python 3.12, Git. On macOS also run `brew install libomp` before setup (required by XGBoost).

```bash
# 1. Clone the repo
git clone https://github.com/Princeadeola/sales-dashboard.git
cd sales-dashboard

# 2. Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
# Download 'Sample - Superstore.csv' from:
# https://www.kaggle.com/datasets/vivek468/superstore-dataset-final
# Then:
mv ~/Downloads/"Sample - Superstore.csv" data/superstore.csv

# 5. Run the pipeline
python -m src.ingest      # Load CSV into SQLite
python -m src.features    # Build feature matrix
python -m src.train       # Train and evaluate models

# 6. Launch the app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Key decisions documented

**Why SQLite over CSV files for data access?**
Enforces a single source of truth. All application code queries the database — no scattered `pd.read_csv()` calls. Swapping to PostgreSQL requires changing one connection string.

**Why temporal train/test split instead of random shuffle?**
Random splits allow future data to leak into training through lag features. We sort by date and split at the 80th percentile — training is always the past, test is always the future.

**Why Ridge Regression over Random Forest and XGBoost?**
429 training rows is too small for complex ensemble methods to generalise. Ridge's L2 regularisation shrinks noisy coefficients and outperforms both tree models on the held-out test set. This is expected behaviour, not a failure.

**Why log1p transform on the target?**
Raw sales skewness of 12.97 caused the model to over-weight large orders. Log transform brings skewness to 0.28 — approximately normal — which satisfies linear model assumptions and reduces RMSE.

---

## Limitations and next steps

- **More data would help.** 4 years of monthly aggregates per group gives ~48 observations per category/region combination. A dedicated time-series model (Prophet, SARIMA) or daily-level modelling would likely improve R².
- **External features** such as promotional calendars, economic indicators, or competitor pricing are the highest-leverage improvement.
- **Prediction intervals** are currently approximated as ±1 RMSE in log space. A production system would use quantile regression or bootstrap resampling for calibrated intervals.
