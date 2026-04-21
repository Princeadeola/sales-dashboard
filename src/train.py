"""
Trains, evaluates, and persists the best forecasting model.
Reads from data/features.parquet. Writes winning model to models/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import json
from dotenv import load_dotenv

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

load_dotenv()

FEATURE_COLS = [
    "year", "month_num", "quarter", "day_of_year",
    "month_sin", "month_cos",
    "lag_1", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_std_3",
    "category_Office Supplies", "category_Technology",
    "region_East", "region_South", "region_West",
]

TARGET_COL = "log_revenue"


def load_features(path: str) -> pd.DataFrame:
    """Load the engineered feature matrix from parquet."""
    df = pd.read_parquet(path)
    df = df.sort_values("month").reset_index(drop=True)
    return df


def temporal_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Split data preserving time order — no shuffling.

    test_ratio=0.2 means the last 20% of months are held out as test.
    With 429 rows this gives ~86 test rows, sufficient for evaluation.
    """
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()

    print(f"[train] Train: {len(train)} rows  ({train['month'].min().date()} → {train['month'].max().date()})")
    print(f"[train] Test:  {len(test)} rows  ({test['month'].min().date()} → {test['month'].max().date()})")

    return train, test


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Generate predictions and compute RMSE, MAE, R² on log-scale target.
    All metrics are computed on log_revenue — not raw revenue —
    to keep them comparable across models.
    """
    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae  = mean_absolute_error(y_test, preds)
    r2   = r2_score(y_test, preds)

    print(f"  {name:<22} RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")

    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2, "predictions": preds}


def plot_results(test_df: pd.DataFrame, results: list, output_dir: str) -> None:
    """
    Two diagnostic plots:
    1. Actual vs predicted revenue (expm1 inverse-transformed back to dollars)
    2. Residual distribution per model — should be centred at zero
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    actual_dollars = np.expm1(test_df[TARGET_COL])

    colors = ["#4C72B0", "#55A868", "#C44E52"]

    for i, result in enumerate(results):
        pred_dollars = np.expm1(result["predictions"])
        axes[0].plot(
            test_df["month"].values,
            pred_dollars,
            label=result["model"],
            color=colors[i],
            linewidth=1.5,
            alpha=0.8,
        )

    axes[0].plot(
        test_df["month"].values,
        actual_dollars,
        label="Actual",
        color="black",
        linewidth=2,
        linestyle="--",
    )
    axes[0].set_title("Actual vs predicted revenue (test set)")
    axes[0].set_ylabel("Revenue ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for i, result in enumerate(results):
        residuals = test_df[TARGET_COL].values - result["predictions"]
        axes[1].hist(residuals, bins=30, alpha=0.5, label=result["model"], color=colors[i])

    axes[1].axvline(0, color="black", linewidth=1.5, linestyle="--")
    axes[1].set_title("Residual distribution (log scale) — should be centred at 0")
    axes[1].set_xlabel("Residual (log_revenue)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[train] Saved plot → {path}")


def train(feature_path: str = "data/features.parquet", model_dir: str = "models") -> None:
    """Full training pipeline: load → split → train → evaluate → save best model."""

    os.makedirs(model_dir, exist_ok=True)

    df = load_features(feature_path)

    train_df, test_df = temporal_split(df)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test  = test_df[FEATURE_COLS]
    y_test  = test_df[TARGET_COL]

    # Scale features — fitted on train only, applied to both splits
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # TimeSeriesSplit respects time order during cross-validation —
    # each fold's validation set is always chronologically after its training set
    tscv = TimeSeriesSplit(n_splits=5)

    print("\n[train] Training models with cross-validated hyperparameter search...")

    models = {
        "Ridge Regression": GridSearchCV(
            Ridge(),
            param_grid={"alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
            cv=tscv,
            scoring="neg_root_mean_squared_error",
        ),
        "Random Forest": GridSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=-1),
            param_grid={
                "n_estimators":     [100, 200],
                "max_depth":        [4, 6, 8],
                "min_samples_leaf": [2, 4],
            },
            cv=tscv,
            scoring="neg_root_mean_squared_error",
        ),
        "XGBoost": GridSearchCV(
            XGBRegressor(random_state=42, verbosity=0),
            param_grid={
                "n_estimators":  [100, 200],
                "max_depth":     [3, 4, 5],
                "learning_rate": [0.01, 0.05, 0.1],
            },
            cv=tscv,
            scoring="neg_root_mean_squared_error",
        ),
    }

    results = []

    print("\n[train] Evaluation on test set:")
    for name, model in models.items():
        # Ridge uses scaled features — tree models use raw
        X_tr = X_train_scaled if name == "Ridge Regression" else X_train
        X_te = X_test_scaled  if name == "Ridge Regression" else X_test

        model.fit(X_tr, y_train)

        # GridSearchCV wraps the model — log the best params found
        print(f"  {name} best params: {model.best_params_}")

        result = evaluate(name, model, X_te, y_test)
        result["model_obj"]   = model
        result["best_params"] = model.best_params_
        results.append(result)

    # Select winner by lowest RMSE on the held-out test set
    best = min(results, key=lambda x: x["rmse"])
    print(f"\n[train] Best model: {best['model']}  (RMSE={best['rmse']:.4f})")

    # Persist winner, scaler, and metadata
    model_path  = os.path.join(model_dir, "best_model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    meta_path   = os.path.join(model_dir, "model_meta.json")

    joblib.dump(best["model_obj"], model_path)
    joblib.dump(scaler, scaler_path)

    meta = {
        "model_name":  best["model"],
        "best_params": best["best_params"],
        "rmse":        round(best["rmse"], 4),
        "mae":         round(best["mae"],  4),
        "r2":          round(best["r2"],   4),
        "feature_cols": FEATURE_COLS,
        "target_col":   TARGET_COL,
        "train_rows":   len(train_df),
        "test_rows":    len(test_df),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[train] Saved model  → {model_path}")
    print(f"[train] Saved scaler → {scaler_path}")
    print(f"[train] Saved meta   → {meta_path}")

    # Final comparison table
    print("\n[train] Model comparison summary:")
    print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
    print("-" * 52)
    for r in sorted(results, key=lambda x: x["rmse"]):
        marker = " ← winner" if r["model"] == best["model"] else ""
        print(f"{r['model']:<25} {r['rmse']:>8.4f} {r['mae']:>8.4f} {r['r2']:>8.4f}{marker}")

    plot_results(test_df, results, model_dir)

    print("\n[train] Complete.")


if __name__ == "__main__":
    train()