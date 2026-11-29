import os
import sys
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT_DIR, "code")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")

if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from ml_engine import (
    is_electric_vehicle,
    estimate_ev_energy_kwh,
    calculate_trip_metrics,
    prepare_dataframe,
    train_and_evaluate_pipelines,
    serialize_pipeline,
)


def test_is_electric_vehicle():
    assert is_electric_vehicle("Electric") is True
    assert is_electric_vehicle("  electric  ") is True
    assert is_electric_vehicle("EV") is True
    assert is_electric_vehicle("Diesel") is False
    assert is_electric_vehicle("Hybrid") is False
    assert is_electric_vehicle(None) is False


def test_prepare_dataframe_sets_ev_fuel_to_zero():
    csv_path = os.path.join(DATASET_DIR, "updated_indian_commercial_vehicles.csv")
    raw = pd.read_csv(csv_path)
    df = prepare_dataframe(raw)

    assert "engine type" in df.columns
    assert "fuel consumption" in df.columns

    ev_rows = df[df["engine type"].apply(is_electric_vehicle)]
    fuel_rows = df[~df["engine type"].apply(is_electric_vehicle)]

    assert len(ev_rows) == 208
    assert (ev_rows["fuel consumption"] == 0.0).all()
    assert (fuel_rows["fuel consumption"] > 0.0).all()


def test_ml_training_and_feature_importance():
    csv_path = os.path.join(DATASET_DIR, "updated_indian_commercial_vehicles.csv")
    df = prepare_dataframe(pd.read_csv(csv_path))
    df_fuel = df[~df["engine type"].apply(is_electric_vehicle)].copy()

    num_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"]
    cat_cols = ["engine type", "Driving Behavior", "Environmental Condition"]

    pipelines, results_df, preds, best_name, imp_df = train_and_evaluate_pipelines(
        df_fuel, num_cols, cat_cols
    )

    assert len(pipelines) == 4
    assert best_name in pipelines
    assert not results_df.empty
    assert "RMSE" in results_df.columns
    assert "CV R² (5-Fold)" in results_df.columns
    assert not imp_df.empty
    assert abs(imp_df["Importance (%)"].sum() - 100.0) < 0.2

    serialized = serialize_pipeline(pipelines[best_name])
    assert len(serialized) > 100


def test_trip_metrics_ev_vs_fuel():
    ev_kwh = estimate_ev_energy_kwh(80, 2.0)
    ev_trip = calculate_trip_metrics("Electric", ev_kwh, 200.0, fuel_price=95.0, ev_tariff=8.0)
    assert ev_trip["is_ev"] is True
    assert ev_trip["fuel_liters"] == 0.0
    assert ev_trip["co2_kg"] == 0.0
    assert ev_trip["energy_kwh"] > 0.0

    diesel_trip = calculate_trip_metrics("Diesel", 12.0, 200.0, fuel_price=95.0, ev_tariff=8.0)
    assert diesel_trip["is_ev"] is False
    assert diesel_trip["fuel_liters"] == 24.0
    assert diesel_trip["trip_cost"] == 2280.0
    assert diesel_trip["co2_kg"] > 0.0


def test_streamlit_app_end_to_end():
    app_path = os.path.join(CODE_DIR, "app.py")
    at = AppTest.from_file(app_path)
    at.run(timeout=45)
    assert not at.exception

    # Switch to commercial dataset containing Electric vehicles
    at.sidebar.selectbox[0].select("updated_indian_commercial_vehicles.csv")
    at.run(timeout=45)
    assert not at.exception

    # Verify heading is Fuel Consumption Prediction App without subtitle
    hero_matches = [m.value for m in at.markdown if "<div class=" in m.value and "hero-card" in m.value]
    assert len(hero_matches) == 1
    assert "Fuel Consumption Prediction App" in hero_matches[0]
    assert "hero-subtitle" not in hero_matches[0]

    # Select EV in Predict tab -> fuel prediction disabled
    veh_sb = at.selectbox(key="predict_vehicle_select")
    ev_opt = [o for o in veh_sb.options if "[Electric]" in o][0]
    veh_sb.select(ev_opt)
    at.run(timeout=20)
    assert not at.exception
    assert any("Electric Vehicle Detected" in w.value for w in at.warning)
    assert not any(b.key == "predict_dataset_btn" for b in at.button)

    # Select Diesel in Predict tab -> fuel prediction card rendered
    veh_sb = at.selectbox(key="predict_vehicle_select")
    fuel_opt = [o for o in veh_sb.options if "[Diesel]" in o][0]
    veh_sb.select(fuel_opt)
    at.run(timeout=20)
    assert not at.exception
    assert any("Predicted Fuel" in m.value for m in at.markdown)

    # Manual Entry -> EV blocked vs Diesel predicted
    at.radio(key="predict_entry_mode").set_value("Manual Entry")
    at.run(timeout=20)
    at.selectbox(key="manual_engine_select").select("Electric")
    at.run(timeout=20)
    assert any("Electric Vehicle Detected" in w.value for w in at.warning)

    at.selectbox(key="manual_engine_select").select("Diesel")
    at.run(timeout=20)
    at.button(key="predict_manual_btn").click()
    at.run(timeout=20)
    assert not at.exception
    assert any("Predicted Fuel" in m.value for m in at.markdown)

    # Filter solely by Electric -> ML training gracefully skipped
    at.sidebar.selectbox[1].select("Electric")
    at.run(timeout=20)
    assert not at.exception
    assert any("Not Applicable" in w.value for w in at.warning)
