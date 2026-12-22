"""
House Price Prediction System - Flask Web Application

Runs an interactive web dashboard and JSON prediction API backed by the trained
scikit-learn regression pipeline saved in model.joblib.

Usage:
    python train_model.py   # Run once to train model & generate charts
    python app.py           # Start web server on http://localhost:5000
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

# Auto-train if artifacts do not exist yet
if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
    import train_model
    train_model.main()

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r", encoding="utf-8") as f:
    METADATA = json.load(f)

OCEAN_OPTIONS = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]

# Preset sample properties for quick exploration
PRESETS = [
    {
        "id": "bay_area",
        "label": "San Francisco Bay Home",
        "values": {
            "median_income": 8.32,
            "housing_median_age": 38,
            "total_rooms": 2150,
            "total_bedrooms": 380,
            "population": 920,
            "households": 360,
            "latitude": 37.85,
            "longitude": -122.24,
            "ocean_proximity": "NEAR BAY",
        },
    },
    {
        "id": "coastal_la",
        "label": "Coastal SoCal District",
        "values": {
            "median_income": 5.45,
            "housing_median_age": 27,
            "total_rooms": 2840,
            "total_bedrooms": 540,
            "population": 1350,
            "households": 510,
            "latitude": 33.98,
            "longitude": -118.45,
            "ocean_proximity": "NEAR OCEAN",
        },
    },
    {
        "id": "inland_starter",
        "label": "Inland Family District",
        "values": {
            "median_income": 3.10,
            "housing_median_age": 18,
            "total_rooms": 2400,
            "total_bedrooms": 480,
            "population": 1480,
            "households": 455,
            "latitude": 36.74,
            "longitude": -119.78,
            "ocean_proximity": "INLAND",
        },
    },
]

# Validation bounds matching California Housing dataset ranges
FIELD_BOUNDS = {
    "longitude": (-124.5, -114.0),
    "latitude": (32.4, 42.1),
    "housing_median_age": (1.0, 52.0),
    "total_rooms": (2.0, 40000.0),
    "total_bedrooms": (1.0, 7000.0),
    "population": (3.0, 36000.0),
    "households": (1.0, 6500.0),
    "median_income": (0.5, 15.0),
}


def prepare_input(payload: dict) -> pd.DataFrame:
    """Validate input fields, add engineered ratios, and return a 1-row DataFrame."""
    row = {}
    for field, (low, high) in FIELD_BOUNDS.items():
        if field not in payload or payload[field] in ("", None):
            raise ValueError(f"Missing required field: {field.replace('_', ' ')}")
        val = float(payload[field])
        if not (low <= val <= high):
            raise ValueError(
                f"{field.replace('_', ' ').title()} must be between {low:g} and {high:g}."
            )
        row[field] = val

    ocean = str(payload.get("ocean_proximity", "")).strip().upper()
    if ocean not in OCEAN_OPTIONS:
        raise ValueError("Invalid ocean proximity selection.")
    row["ocean_proximity"] = ocean

    if row["total_bedrooms"] > row["total_rooms"]:
        raise ValueError("Total bedrooms cannot exceed total rooms.")

    # Compute engineered ratio features identical to train_model.py
    row["rooms_per_household"] = row["total_rooms"] / row["households"]
    row["bedrooms_per_room"] = row["total_bedrooms"] / row["total_rooms"]
    row["population_per_household"] = row["population"] / row["households"]
    return pd.DataFrame([row])


def classify_tier(price: float) -> tuple[str, str]:
    """Return a market tier label and CSS badge class based on dataset quartiles."""
    if price >= 350000:
        return "Premium Market", "tier-premium"
    if price >= 220000:
        return "Upper-Mid Market", "tier-upper"
    if price >= 140000:
        return "Mid Market", "tier-mid"
    return "Affordable Market", "tier-budget"


def compute_prediction(payload: dict) -> dict:
    """Run prediction pipeline and package formatted metrics for UI or API."""
    df_in = prepare_input(payload)
    raw_pred = float(model.predict(df_in)[0])
    predicted_price = float(np.clip(raw_pred, 14999.0, 500001.0))

    mae = float(METADATA["best_mae"])
    low_est = max(14999.0, predicted_price - mae)
    high_est = min(500001.0, predicted_price + mae)

    tier_label, tier_class = classify_tier(predicted_price)
    median_price = float(METADATA["dataset"]["price_median"])
    diff_pct = ((predicted_price - median_price) / median_price) * 100.0

    # Estimated annual income in USD (dataset median_income is in $10,000 units)
    annual_income = float(df_in["median_income"].iloc[0]) * 10000.0
    price_to_income = predicted_price / annual_income if annual_income > 0 else 0.0

    return {
        "predicted_price": round(predicted_price, 2),
        "predicted_formatted": f"${predicted_price:,.0f}",
        "range_low": f"${low_est:,.0f}",
        "range_high": f"${high_est:,.0f}",
        "tier_label": tier_label,
        "tier_class": tier_class,
        "diff_from_median_pct": round(diff_pct, 1),
        "rooms_per_household": round(float(df_in["rooms_per_household"].iloc[0]), 2),
        "bedrooms_per_room_pct": round(float(df_in["bedrooms_per_room"].iloc[0]) * 100.0, 1),
        "pop_per_household": round(float(df_in["population_per_household"].iloc[0]), 2),
        "annual_income_formatted": f"${annual_income:,.0f}",
        "price_to_income": round(price_to_income, 2),
        "model_used": METADATA["best_model"],
        "r2_score": METADATA["best_r2"],
    }


@app.route("/", methods=["GET", "POST"])
def index():
    """Render main dashboard and handle form submission."""
    form_values = dict(PRESETS[0]["values"])
    prediction = None
    error = None

    if request.method == "POST":
        form_values = {k: request.form.get(k, "") for k in list(FIELD_BOUNDS.keys()) + ["ocean_proximity"]}
        try:
            prediction = compute_prediction(form_values)
        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        metadata=METADATA,
        ocean_options=OCEAN_OPTIONS,
        presets=PRESETS,
        form_values=form_values,
        prediction=prediction,
        error=error,
        active_tab=request.form.get("active_tab", "predict"),
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON REST API endpoint for programmatic house price prediction."""
    payload = request.get_json(silent=True) or {}
    try:
        result = compute_prediction(payload)
        return jsonify({"status": "ok", "prediction": result})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/health", methods=["GET"])
def api_health():
    """Simple health-check endpoint."""
    return jsonify({"status": "ok", "model": METADATA["best_model"], "r2": METADATA["best_r2"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"House Price Prediction System running at http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
