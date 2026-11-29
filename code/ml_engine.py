import io
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODEL_BUILDERS = {
    "Linear Regression": lambda: LinearRegression(),
    "Decision Tree": lambda: DecisionTreeRegressor(random_state=42),
    "Random Forest": lambda: RandomForestRegressor(random_state=42, n_estimators=100, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=42, n_estimators=100),
}

IOT_COLUMNS = [
    "Fuel Sensors",
    "GPS Tracking System",
    "Environmental Monitoring Device",
]


def is_electric_vehicle(engine_val):
    """Check if an engine type corresponds to an Electric Vehicle (EV)."""
    if pd.isna(engine_val):
        return False
    val = str(engine_val).strip().lower()
    return "electric" in val or val == "ev"


def _driving_multiplier(val):
    v = str(val).strip().lower()
    if any(k in v for k in ["heavy", "construction", "city", "last-mile", "urban delivery"]):
        return 1.18
    if "highway" in v and "urban" not in v:
        return 0.90
    if "rural" in v:
        return 1.05
    return 1.00


def _env_multiplier(val):
    v = str(val).strip().lower()
    if any(k in v for k in ["rugged", "off-road", "extreme", "rain", "hot", "humid"]):
        return 1.12
    return 1.00


def _engine_fuel_multiplier(val):
    v = str(val).strip().lower()
    if is_electric_vehicle(v):
        return 0.0
    if "hybrid" in v:
        return 0.72
    if "cng/diesel" in v:
        return 0.88
    if "cng" in v:
        return 0.85
    if "diesel" in v:
        return 0.90
    if "lpg" in v:
        return 1.05
    return 1.00


def estimate_ev_energy_kwh(speed, load_capacity, driving_behavior="Standard", env_condition="All Weather"):
    """Estimate EV electricity consumption in kWh/100km (completely separate from fuel)."""
    base_kwh = 13.0 + 0.07 * float(speed) + 1.45 * float(load_capacity)
    kwh = base_kwh * _driving_multiplier(driving_behavior) * _env_multiplier(env_condition)
    return max(10.0, float(kwh))


def get_co2_factor_kg_per_liter(engine_type):
    """Return approximate tailpipe CO2 emission factor (kg per liter/unit) by engine type."""
    val = str(engine_type).strip().lower()
    if is_electric_vehicle(val):
        return 0.0
    if "diesel" in val:
        return 2.68
    if "cng" in val:
        return 2.00
    if "lpg" in val:
        return 1.51
    return 2.31  # Petrol / Hybrid gasoline baseline


def calculate_trip_metrics(engine_type, per_100km_rate, distance_km, fuel_price, ev_tariff):
    """Calculate trip energy/fuel usage, estimated cost, and tailpipe CO2 emissions."""
    dist_factor = float(distance_km) / 100.0
    if is_electric_vehicle(engine_type):
        kwh_used = float(per_100km_rate) * dist_factor
        return {
            "is_ev": True,
            "fuel_liters": 0.0,
            "energy_kwh": round(kwh_used, 2),
            "trip_cost": round(kwh_used * float(ev_tariff), 2),
            "co2_kg": 0.0,
        }

    liters_used = float(per_100km_rate) * dist_factor
    co2_kg = liters_used * get_co2_factor_kg_per_liter(engine_type)
    return {
        "is_ev": False,
        "fuel_liters": round(liters_used, 2),
        "energy_kwh": 0.0,
        "trip_cost": round(liters_used * float(fuel_price), 2),
        "co2_kg": round(co2_kg, 2),
    }


def prepare_dataframe(raw_df):
    """Standardize columns, clean strings, and generate realistic synthetic targets if missing."""
    df = raw_df.copy()

    if "engine type" not in df.columns and "Engine Type" in df.columns:
        df.rename(columns={"Engine Type": "engine type"}, inplace=True)

    for col in ["engine type", "Driving Behavior", "Environmental Condition", "Vehicle Name"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    if (
        "fuel consumption" not in df.columns
        and "Top Speed (km/h)" in df.columns
        and "Load Capacity (tonnes)" in df.columns
    ):
        np.random.seed(42)
        speed = pd.to_numeric(df["Top Speed (km/h)"], errors="coerce").fillna(80.0)
        load = pd.to_numeric(df["Load Capacity (tonnes)"], errors="coerce").fillna(1.0)
        base = 0.04 * speed + 0.32 * load + 0.00025 * (speed ** 2)

        eng_mult = (
            df["engine type"].apply(_engine_fuel_multiplier)
            if "engine type" in df.columns
            else pd.Series(1.0, index=df.index)
        )
        drv_mult = (
            df["Driving Behavior"].apply(_driving_multiplier)
            if "Driving Behavior" in df.columns
            else pd.Series(1.0, index=df.index)
        )
        env_mult = (
            df["Environmental Condition"].apply(_env_multiplier)
            if "Environmental Condition" in df.columns
            else pd.Series(1.0, index=df.index)
        )

        noise = np.random.normal(0, 0.4, len(df))
        fuel_vals = (base * eng_mult * drv_mult * env_mult + noise).clip(lower=1.5)

        if "engine type" in df.columns:
            ev_mask = df["engine type"].apply(is_electric_vehicle)
            fuel_vals = np.where(ev_mask, 0.0, fuel_vals)

        df["fuel consumption"] = np.round(fuel_vals, 2)

    return df


def extract_feature_importance(pipeline, numeric_cols, categorical_cols):
    """Aggregate normalized feature importance scores back to original feature columns."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    if hasattr(regressor, "feature_importances_"):
        raw_weights = np.abs(regressor.feature_importances_)
    elif hasattr(regressor, "coef_"):
        raw_weights = np.abs(np.ravel(regressor.coef_))
    else:
        return pd.DataFrame(columns=["Feature", "Importance (%)"])

    feature_names = preprocessor.get_feature_names_out()
    aggregated = {}

    for fname, weight in zip(feature_names, raw_weights):
        if fname.startswith("num__"):
            base_name = fname[len("num__"):]
        elif fname.startswith("cat__"):
            rest = fname[len("cat__"):]
            matched_cat = next((c for c in categorical_cols if rest.startswith(f"{c}_")), rest)
            base_name = matched_cat
        else:
            base_name = fname
        aggregated[base_name] = aggregated.get(base_name, 0.0) + float(weight)

    total = sum(aggregated.values())
    if total <= 0:
        return pd.DataFrame(columns=["Feature", "Importance (%)"])

    rows = [
        {"Feature": feat, "Importance (%)": round((val / total) * 100.0, 2)}
        for feat, val in aggregated.items()
    ]
    return pd.DataFrame(rows).sort_values(by="Importance (%)", ascending=False).reset_index(drop=True)


def train_and_evaluate_pipelines(df_train, numeric_cols, categorical_cols):
    """Train OneHotEncoder + StandardScaler ML pipelines on fuel-powered vehicles."""
    feature_cols = numeric_cols + categorical_cols
    clean_df = df_train[feature_cols + ["fuel consumption"]].dropna()

    if len(clean_df) < 5:
        return {}, pd.DataFrame(), {}, None, pd.DataFrame()

    X = clean_df[feature_cols]
    y = clean_df["fuel consumption"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    transformers = [("num", StandardScaler(), numeric_cols)]
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers)

    cv_folds = 5 if len(clean_df) >= 25 else (3 if len(clean_df) >= 9 else None)

    trained_pipelines = {}
    results = []
    predictions = {}

    for name, builder in MODEL_BUILDERS.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", builder()),
        ])
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe
        y_pred = pipe.predict(X_test)

        cv_r2 = None
        if cv_folds:
            cv_scores = cross_val_score(pipe, X, y, cv=cv_folds, scoring="r2")
            cv_r2 = round(float(np.mean(cv_scores)), 4)

        mse_val = mean_squared_error(y_test, y_pred)
        rmse_val = float(np.sqrt(mse_val))
        row = {
            "Model": name,
            "R²": round(r2_score(y_test, y_pred), 4),
            "MAE": round(mean_absolute_error(y_test, y_pred), 4),
            "RMSE": round(rmse_val, 4),
            "MSE": round(mse_val, 4),
        }
        if cv_r2 is not None:
            row[f"CV R² ({cv_folds}-Fold)"] = cv_r2
        results.append(row)
        predictions[name] = (y_test, y_pred)

    df_results = pd.DataFrame(results).sort_values(by="R²", ascending=False).reset_index(drop=True)
    best_model_name = df_results.loc[0, "Model"] if not df_results.empty else None
    importance_df = (
        extract_feature_importance(trained_pipelines[best_model_name], numeric_cols, categorical_cols)
        if best_model_name
        else pd.DataFrame()
    )
    return trained_pipelines, df_results, predictions, best_model_name, importance_df


def predict_single_vehicle(pipeline, df_ref, top_speed, load_capacity, engine_type, driving_behavior, env_condition):
    """Run a single-row prediction using the active trained ML pipeline."""
    input_row = pd.DataFrame([{
        "Top Speed (km/h)": top_speed,
        "Load Capacity (tonnes)": load_capacity,
        "engine type": engine_type,
        "Driving Behavior": driving_behavior,
        "Environmental Condition": env_condition,
    }])
    feature_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"] + [
        c for c in ["engine type", "Driving Behavior", "Environmental Condition"] if c in df_ref.columns
    ]
    return float(pipeline.predict(input_row[feature_cols])[0])


def serialize_pipeline(pipeline):
    """Serialize a trained sklearn Pipeline into bytes for download."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getvalue()
