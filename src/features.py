"""
Builds the ML-ready feature matrix from raw orders in SQLite.
Output: a parquet file at data/features.parquet consumed by train.py.
"""

import pandas as pd
import numpy as np
import sqlite3
import os
from dotenv import load_dotenv

load_dotenv()


def load_orders(db_path: str) -> pd.DataFrame:
    """Read raw orders from SQLite and parse dates."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT order_date, category, region, sales FROM orders", conn)
    conn.close()

    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse order-level rows into monthly revenue per category/region group.

    Each row in the output represents one month × category × region combination.
    This is the unit of prediction: 'what will Technology/West earn next month?'
    """
    df["month_period"] = df["order_date"].dt.to_period("M")

    monthly = (
        df.groupby(["month_period", "category", "region"])["sales"]
        .sum()
        .reset_index()
    )

    monthly["month_period"] = monthly["month_period"].dt.to_timestamp()
    monthly = monthly.rename(columns={"month_period": "month", "sales": "revenue"})
    monthly = monthly.sort_values(["category", "region", "month"]).reset_index(drop=True)

    return monthly


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract calendar signals from the month column.

    These capture seasonality — the model learns that Q4 consistently
    outperforms Q1 without needing to see future data.
    """
    df["year"]        = df["month"].dt.year
    df["month_num"]   = df["month"].dt.month
    df["quarter"]     = df["month"].dt.quarter
    df["day_of_year"] = df["month"].dt.day_of_year

    # Cyclical encoding for month — preserves the circular nature of time
    # (month 12 and month 1 are adjacent, not 11 apart)
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag and rolling window features per category/region group.

    Lags give the model direct access to recent history.
    Rolling means smooth out noise and capture trend direction.
    All operations are grouped — lag_1 for Technology/West only
    looks back at Technology/West, never cross-contaminating groups.
    """
    df = df.sort_values(["category", "region", "month"]).reset_index(drop=True)

    group = df.groupby(["category", "region"])["revenue"]

    # Lag features: revenue N months ago for this exact group
    df["lag_1"]  = group.shift(1)
    df["lag_3"]  = group.shift(3)
    df["lag_6"]  = group.shift(6)
    df["lag_12"] = group.shift(12)

    # Rolling features — shift first at DataFrame level, then roll within group
    # This avoids the pandas 2.x MultiIndex issue with chained GroupBy.shift().rolling()
    df["_revenue_lag1"] = group.shift(1)

    roll_group = df.groupby(["category", "region"])["_revenue_lag1"]
    df["rolling_mean_3"] = roll_group.transform(lambda x: x.rolling(3).mean())
    df["rolling_mean_6"] = roll_group.transform(lambda x: x.rolling(6).mean())
    df["rolling_std_3"]  = roll_group.transform(lambda x: x.rolling(3).std())

    # Drop the temporary helper column
    df = df.drop(columns=["_revenue_lag1"])

    return df

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode category and region.

    Tree-based models (RF, XGBoost) can handle label encoding,
    but one-hot encoding keeps this pipeline compatible with linear models too.
    drop_first=True avoids the dummy variable trap (perfect multicollinearity).
    """
    df = pd.get_dummies(df, columns=["category", "region"], drop_first=True)
    return df


def apply_log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p to revenue to normalise the target distribution.

    EDA confirmed skewness of 12.97 raw vs 0.28 log-transformed.
    log1p handles zero-revenue months safely (log(0) is undefined, log(1+0)=0).
    Predictions are inverse-transformed with expm1() before display.
    """
    df["log_revenue"] = np.log1p(df["revenue"])
    return df


def build_features(db_path: str, output_path: str) -> pd.DataFrame:
    """
    Full feature engineering pipeline. Writes parquet to output_path.

    Parquet is preferred over CSV for intermediate data — it preserves
    dtypes, is faster to read/write, and compresses significantly better.
    """
    print("[features] Loading orders...")
    df = load_orders(db_path)

    print("[features] Aggregating to monthly revenue...")
    df = aggregate_monthly(df)
    print(f"[features] Monthly groups: {len(df)} rows ({df['category'].nunique()} categories × {df['region'].nunique()} regions × {df['month'].nunique()} months)")

    print("[features] Adding time features...")
    df = add_time_features(df)

    print("[features] Adding lag and rolling features...")
    df = add_lag_features(df)

    print("[features] Dropping rows with NaN lags (insufficient history)...")
    before = len(df)
    df = df.dropna(subset=["lag_1", "lag_3", "lag_6", "lag_12"])
    print(f"[features] Dropped {before - len(df)} rows → {len(df)} usable rows")

    print("[features] Encoding categoricals...")
    df = encode_categoricals(df)

    print("[features] Applying log transform to target...")
    df = apply_log_transform(df)

    print(f"[features] Writing to {output_path}...")
    df.to_parquet(output_path, index=False)

    print(f"[features] Done. Feature matrix shape: {df.shape}")
    print(f"[features] Columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    db_path  = os.getenv("DB_PATH", "db/sales.db")
    out_path = "data/features.parquet"
    build_features(db_path, out_path)