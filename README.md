# Fuel Consumption Prediction App

A Streamlit machine learning dashboard for exploring vehicle datasets, comparing regression models for fuel-powered fleets (ICE & Hybrid), estimating Electric Vehicle electricity usage separately, comparing trip costs & CO₂ emissions, and exporting batch predictions.

## Project Structure

```text
fuelconsumptionapp/
├── code/
│   ├── app.py              # Main Streamlit application & UI routing
│   ├── ml_engine.py        # Data preparation, ML pipelines, EV energy & trip calculators
│   ├── design.py           # Theme-adaptive HTML card & component renderers
│   ├── styles.css          # Custom CSS styling
│   └── requirements.txt    # Python dependencies
├── dataset/
│   ├── aggregated_indian_vehicles.csv
│   └── updated_indian_commercial_vehicles.csv
├── tests/
│   └── test_app.py         # Unit & Streamlit AppTest suite
└── README.md
```

## Key Features

* **Automatic Electric Vehicle (EV) Handling:** EVs are excluded from fuel consumption model training and blocked from fuel prediction (showing `0.00 L / N/A` for fuel alongside an electricity-only `kWh/100km` estimate).
* **Cached ML Pipelines:** `OneHotEncoder` + `StandardScaler` pipelines for `Linear Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting`, including 5-fold cross-validation (`CV R²`), model comparison charts, feature importance, residual error plots, and `.joblib` model export.
* **Exploratory Data Analysis & IoT Insights:** Interactive Altair distributions, engine composition donut chart, correlation heatmap, and IoT/sensor coverage breakdown.
* **Vehicle Comparison & Trip Cost Calculator:** Side-by-side comparison of trip fuel/kWh usage, trip cost, and tailpipe CO₂ emissions.
* **Custom CSV Upload & Batch Export:** Upload custom vehicle CSVs and export batch predictions (`N/A (Electric Vehicle)` for EV rows).

## Setup & Usage

```bash
pip install -r code/requirements.txt
streamlit run code/app.py
```

## Running Tests

```bash
pytest tests/test_app.py
```
