"""
Constructs the next-month feature vector and runs inference.
Mirrors the feature engineering in features.py exactly —
any drift between training features and inference features
causes silent, hard-to-debug prediction errors.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os


def load_model_artifacts(model_dir: str = "models"):
    """Load the saved model, scaler, and metadata from disk."""
    model  = joblib.load(os.path.join(model_dir, "best_model.joblib"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))

    with open(os.path.join(model_dir, "model_meta.json")) as f:
        meta = json.load(f)

    return model, scaler, meta


def build_forecast_features(
    monthly_df: pd.DataFrame,
    category: str,
    region: str,
    target_month: pd.Timestamp,
) -> pd.DataFrame:
    """
    Construct a single-row feature vector for the target month.

    Replicates the full feature engineering pipeline on live data.
    Returns a DataFrame with exactly the columns the model was trained on.
    """
    df = monthly_df.sort_values("month").copy()

    # Time features
    row = {
        "year":        target_month.year,
        "month_num":   target_month.month,
        "quarter":     target_month.quarter,
        "day_of_year": target_month.day_of_year,
        "month_sin":   np.sin(2 * np.pi * target_month.month / 12),
        "month_cos":   np.cos(2 * np.pi * target_month.month / 12),
    }

    # Lag features — look back from target_month into historical revenue
    rev = df.set_index("month")["revenue"]

    def lag(n):
        """Return revenue n months before target_month, or NaN if unavailable."""
        key = target_month - pd.DateOffset(months=n)
        return rev.get(key, np.nan)

    row["lag_1"]  = lag(1)
    row["lag_3"]  = lag(3)
    row["lag_6"]  = lag(6)
    row["lag_12"] = lag(12)

    # Rolling means over the last N months before target_month
    recent = df[df["month"] < target_month].tail(6)["revenue"]
    row["rolling_mean_3"] = recent.tail(3).mean() if len(recent) >= 3 else np.nan
    row["rolling_mean_6"] = recent.tail(6).mean() if len(recent) >= 6 else np.nan
    row["rolling_std_3"]  = recent.tail(3).std()  if len(recent) >= 3 else np.nan

    # Categorical one-hot encoding — must match training encoding exactly
    # Reference categories (dropped): Furniture, Central
    row["category_Office Supplies"] = int(category == "Office Supplies")
    row["category_Technology"]      = int(category == "Technology")
    row["region_East"]              = int(region == "East")
    row["region_South"]             = int(region == "South")
    row["region_West"]              = int(region == "West")

    return pd.DataFrame([row])


def predict_next_month(
    monthly_df: pd.DataFrame,
    category: str,
    region: str,
    model_dir: str = "models",
) -> dict:
    """
    Return a revenue forecast for the month following the last available data.

    Confidence interval is approximated as ±1 RMSE (in log space),
    inverse-transformed to dollars. This is a pragmatic approximation —
    a production system would use quantile regression or bootstrapping.
    """
    model, scaler, meta = load_model_artifacts(model_dir)

    last_month   = monthly_df["month"].max()
    target_month = last_month + pd.DateOffset(months=1)

    feature_cols = meta["feature_cols"]
    rmse         = meta["rmse"]

    X = build_forecast_features(monthly_df, category, region, target_month)
    X = X[feature_cols]  # enforce column order

    # Ridge requires scaled input — scaler was fitted on training data
    X_scaled = scaler.transform(X)

    log_pred = model.predict(X_scaled)[0]

    # Confidence bounds in log space, then inverse-transformed
    pred_dollars  = np.expm1(log_pred)
    lower_dollars = np.expm1(log_pred - rmse)
    upper_dollars = np.expm1(log_pred + rmse)

    return {
        "target_month":  target_month.strftime("%B %Y"),
        "predicted":     round(pred_dollars, 2),
        "lower":         round(lower_dollars, 2),
        "upper":         round(upper_dollars, 2),
        "model_name":    meta["model_name"],
        "model_rmse":    meta["rmse"],
        "model_r2":      meta["r2"],
    }