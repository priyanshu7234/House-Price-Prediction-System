"""
House Price Prediction System - Model Training & Evaluation Script

Dataset: California Housing Dataset (housing.csv, 20,640 records, 1990 U.S. Census)
Source:  https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv

This script:
1. Loads and inspects housing.csv
2. Engineers domain-relevant ratio features
3. Builds a scikit-learn preprocessing pipeline (median imputation, scaling, one-hot encoding)
4. Trains and compares four regression models
5. Saves the best model pipeline to model.joblib and metrics to metrics.json
6. Generates high-resolution EDA and evaluation charts in static/charts/
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "housing.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
CHARTS_DIR = os.path.join(BASE_DIR, "static", "charts")

RAW_NUMERIC_COLS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
ENGINEERED_COLS = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]
NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_COLS
CATEGORICAL_COLS = ["ocean_proximity"]
TARGET_COL = "median_house_value"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create intuitive ratio features from raw housing block-group counts."""
    out = df.copy()
    safe_households = out["households"].replace(0, np.nan)
    safe_rooms = out["total_rooms"].replace(0, np.nan)
    out["rooms_per_household"] = out["total_rooms"] / safe_households
    out["bedrooms_per_room"] = out["total_bedrooms"] / safe_rooms
    out["population_per_household"] = out["population"] / safe_households
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ]
    )


def save_charts(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    results_list: list,
    best_model_name: str,
    rf_feature_importances: dict,
) -> None:
    """Generate clean, publication-quality charts for the web UI and PDF report."""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)

    primary = "#1d4ed8"
    accent = "#0f766e"
    muted = "#64748b"

    # 1. Price Distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=160)
    sns.histplot(df[TARGET_COL] / 1000.0, bins=40, kde=True, color=primary, alpha=0.72, ax=ax)
    ax.axvline(df[TARGET_COL].median() / 1000.0, color="#dc2626", linestyle="--", linewidth=1.6,
               label=f"Median: ${df[TARGET_COL].median():,.0f}")
    ax.axvline(df[TARGET_COL].mean() / 1000.0, color=accent, linestyle="--", linewidth=1.6,
               label=f"Mean: ${df[TARGET_COL].mean():,.0f}")
    ax.set_title("Distribution of Median House Values (California)", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Median House Value ($ Thousands)")
    ax.set_ylabel("Number of Districts")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "price_distribution.png"), bbox_inches="tight")
    plt.close(fig)

    # 2. Geographic Price Map
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=160)
    scatter = ax.scatter(
        df["longitude"],
        df["latitude"],
        c=df[TARGET_COL] / 1000.0,
        cmap="viridis",
        alpha=0.5,
        s=np.clip(df["population"] / 120.0, 4, 80),
        linewidths=0,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Median House Value ($ Thousands)")
    ax.set_title("California House Prices by Location (Marker Size = Population)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "geo_prices.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. Model Comparison (R2 & RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), dpi=160)
    names = [r["model"] for r in results_list]
    r2_vals = [r["r2"] for r in results_list]
    rmse_vals = [r["rmse"] / 1000.0 for r in results_list]
    colors = [accent if n == best_model_name else "#94a3b8" for n in names]

    bars1 = axes[0].barh(names, r2_vals, color=colors, edgecolor="none", height=0.55)
    axes[0].set_xlim(0, 1.0)
    axes[0].set_title("R² Score (Higher is Better)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("R² Score")
    for bar, val in zip(bars1, r2_vals):
        axes[0].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                     va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    bars2 = axes[1].barh(names, rmse_vals, color=colors, edgecolor="none", height=0.55)
    axes[1].set_xlim(0, max(rmse_vals) * 1.24)
    axes[1].set_title("RMSE in $K (Lower is Better)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("RMSE ($ Thousands)")
    for bar, val in zip(bars2, rmse_vals):
        axes[1].text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"${val:.1f}K",
                     va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    fig.suptitle("Regression Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "model_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # 4. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=160)
    sample_idx = np.random.RandomState(42).choice(len(y_test), size=min(1500, len(y_test)), replace=False)
    actual_k = y_test.to_numpy()[sample_idx] / 1000.0
    pred_k = y_pred[sample_idx] / 1000.0
    ax.scatter(actual_k, pred_k, alpha=0.35, s=16, color=primary, edgecolors="none", label="Test Samples")
    lims = [0, 520]
    ax.plot(lims, lims, color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal Fit (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Actual vs. Predicted Values ({best_model_name})", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Actual Median House Value ($ Thousands)")
    ax.set_ylabel("Predicted Median House Value ($ Thousands)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "actual_vs_predicted.png"), bbox_inches="tight")
    plt.close(fig)

    # 5. Feature Importance (from Random Forest)
    sorted_items = sorted(rf_feature_importances.items(), key=lambda x: x[1], reverse=True)[:10][::-1]
    labels = [k.replace("_", " ").replace("cat  ", "").replace("num  ", "").title() for k, _ in sorted_items]
    values = [v * 100.0 for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    bars = ax.barh(labels, values, color=primary, height=0.62)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title("Top 10 Most Important Features (Random Forest)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Relative Importance (%)")
    for bar, val in zip(bars, values):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", fontsize=9.2, color="#0f172a")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "feature_importance.png"), bbox_inches="tight")
    plt.close(fig)

    # 6. Median House Value by Ocean Proximity
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    order = df.groupby("ocean_proximity")[TARGET_COL].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="ocean_proximity", y=df[TARGET_COL] / 1000.0, order=order, palette="Blues_r", ax=ax)
    ax.set_title("House Value Distribution by Ocean Proximity", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Ocean Proximity")
    ax.set_ylabel("Median House Value ($ Thousands)")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "ocean_proximity_boxplot.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 6 charts to {CHARTS_DIR}")


def main() -> None:
    print("Loading dataset:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns.")
    missing_counts = df.isnull().sum()
    print("Missing values:\n", missing_counts[missing_counts > 0])

    df_feat = add_features(df)
    X = df_feat[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df_feat[TARGET_COL]

    # Stratified split on binned median_income for representative train/test sets
    income_bins = pd.cut(df_feat["median_income"], bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1, 2, 3, 4, 5])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=income_bins
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.07, max_depth=8, random_state=42
        ),
    }

    trained_pipelines = {}
    results_list = []
    rf_feature_importances = {}

    for name, estimator in candidate_models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        preds = np.clip(preds, 14999.0, 500001.0)

        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        results_list.append(
            {"model": name, "r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2)}
        )
        trained_pipelines[name] = (pipeline, preds, r2, mae, rmse)
        print(f"  -> R2={r2:.4f} | MAE=${mae:,.2f} | RMSE=${rmse:,.2f}")

        if name == "Random Forest":
            feat_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            importances = pipeline.named_steps["model"].feature_importances_
            rf_feature_importances = {
                str(fn): float(imp) for fn, imp in zip(feat_names, importances)
            }

    # Sort models by R2 descending
    results_list.sort(key=lambda r: r["r2"], reverse=True)
    best_model_name = results_list[0]["model"]
    best_pipeline, best_preds, best_r2, best_mae, best_rmse = trained_pipelines[best_model_name]

    print(f"\nBest Model: {best_model_name} (R2={best_r2:.4f}, MAE=${best_mae:,.2f}, RMSE=${best_rmse:,.2f})")

    # Save best pipeline
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved model pipeline to {MODEL_PATH}")

    # Generate diagnostic charts
    save_charts(df, y_test, best_preds, results_list, best_model_name, rf_feature_importances)

    # Persist metrics and dataset summary for the web UI and report
    ocean_summary = (
        df.groupby("ocean_proximity")[TARGET_COL]
        .agg(["count", "median", "mean"])
        .round(2)
        .reset_index()
        .sort_values("median", ascending=False)
        .to_dict(orient="records")
    )

    sample_rows = df.head(8).fillna("N/A").to_dict(orient="records")

    metadata = {
        "best_model": best_model_name,
        "best_r2": round(best_r2, 4),
        "best_mae": round(best_mae, 2),
        "best_rmse": round(best_rmse, 2),
        "models": results_list,
        "dataset": {
            "name": "California Housing Dataset",
            "filename": "housing.csv",
            "source": "1990 U.S. Census (via Aurélien Géron / handson-ml repository)",
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "missing_bedrooms": int(df["total_bedrooms"].isnull().sum()),
            "price_min": round(float(df[TARGET_COL].min()), 2),
            "price_median": round(float(df[TARGET_COL].median()), 2),
            "price_mean": round(float(df[TARGET_COL].mean()), 2),
            "price_max": round(float(df[TARGET_COL].max()), 2),
            "ocean_summary": ocean_summary,
            "sample_rows": sample_rows,
        },
        "top_features": [
            {"feature": k.replace("num__", "").replace("cat__", "").replace("_", " ").title(), "importance": round(v * 100, 2)}
            for k, v in sorted(rf_feature_importances.items(), key=lambda x: x[1], reverse=True)[:8]
        ],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metrics and metadata to {METRICS_PATH}")


if __name__ == "__main__":
    main()
