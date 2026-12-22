# House Price Prediction System

An end-to-end machine learning web application that predicts median house values in California using district-level census attributes.

## Deliverables Included
| Mandatory Item | File(s) | Description |
|---|---|---|
| **1. Code File** | `train_model.py`, `app.py`, `house_price_prediction.ipynb`, `templates/`, `static/` | Complete ML pipeline, Flask web app, REST API, and Jupyter notebook |
| **2. Dataset** | `housing.csv` | Real California Housing Dataset (20,640 rows × 10 columns) |
| **3. Requirements File** | `requirements.txt` | All required Python packages |
| **4. Project Report** | `Project_Report.pdf` | Overview, dataset details, ML evaluation, and real UI screenshots |

## Dataset Source
- **Name:** California Housing Dataset (1990 U.S. Census, Pace & Barry 1997)
- **URL:** `https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv`
- **Size:** 20,640 records, 10 columns (`total_bedrooms` has 207 missing values handled via median imputation)

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models, evaluate metrics, and generate charts
python train_model.py

# 3. Start the web application
python app.py
```
Then open **http://localhost:5000** in your browser.

## REST API
Send a `POST` request to `/api/predict`:
```json
{
  "median_income": 8.32,
  "housing_median_age": 38,
  "total_rooms": 2150,
  "total_bedrooms": 380,
  "population": 920,
  "households": 360,
  "latitude": 37.85,
  "longitude": -122.24,
  "ocean_proximity": "NEAR BAY"
}
```
Health check: `GET /api/health`
