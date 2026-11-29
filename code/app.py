import os
import io
import sys
import glob
import hashlib
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

# Ensure local module imports work regardless of current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from design import (
    PRIMARY_TEAL,
    EV_BLUE,
    BEST_MODEL_COLOR,
    OTHER_MODEL_COLOR,
    WARNING_AMBER,
    RESIDUAL_PURPLE,
    HIST_PALETTE,
    inject_custom_css,
    style_altair_chart,
    render_hero_banner,
    render_sidebar_label,
    render_vehicle_spec_card,
    render_ev_prediction_card,
    render_fuel_prediction_card,
    render_vertical_spacer,
    render_trip_summary_card,
)
from ml_engine import (
    MODEL_BUILDERS,
    IOT_COLUMNS,
    is_electric_vehicle,
    estimate_ev_energy_kwh,
    calculate_trip_metrics,
    prepare_dataframe,
    train_and_evaluate_pipelines,
    predict_single_vehicle,
    serialize_pipeline,
)

st.set_page_config(
    page_title="Fuel Consumption Prediction App",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


# ----------------------------------
# Cached Data & ML Wrappers
# ----------------------------------
@st.cache_data(show_spinner=False)
def load_csv_from_path(filepath):
    return pd.read_csv(filepath)


@st.cache_data(show_spinner=False)
def load_csv_from_bytes(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def get_prepared_dataframe(raw_df):
    return prepare_dataframe(raw_df)


@st.cache_resource(show_spinner="Training ML models...")
def get_trained_pipelines(cache_key, _df_train, numeric_cols, categorical_cols):
    return train_and_evaluate_pipelines(_df_train, numeric_cols, categorical_cols)


def _format_vehicle_options(df):
    labels = []
    for i in df.index.tolist():
        name_str = f"{df.loc[i, 'Vehicle Name']} - " if "Vehicle Name" in df.columns else ""
        engine_str = f"[{df.loc[i, 'engine type']}] " if "engine type" in df.columns else ""
        speed_str = f"{df.loc[i, 'Top Speed (km/h)']} km/h" if "Top Speed (km/h)" in df.columns else ""
        load_str = f", {df.loc[i, 'Load Capacity (tonnes)']} t" if "Load Capacity (tonnes)" in df.columns else ""
        labels.append(f"{i}: {name_str}{engine_str}{speed_str}{load_str}")
    return labels


# ----------------------------------
# UI Tab Renderers
# ----------------------------------
def render_predict_tab(full_df, filtered_df, selected_engine, trained_models, best_model_name):
    if filtered_df.empty:
        st.info("No vehicles available under the current dataset/filter.")
        return

    col_ctrl, col_out = st.columns([1.05, 1.35], gap="large")

    with col_ctrl:
        with st.container(border=True):
            entry_mode = st.radio(
                "Input Method",
                ["Select from Dataset", "Manual Entry"],
                horizontal=True,
                key="predict_entry_mode",
            )

            model_names = list(MODEL_BUILDERS.keys())
            default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0

            if entry_mode == "Select from Dataset":
                search_query = st.text_input(
                    "Search Vehicle (optional)",
                    placeholder="Type name or engine (e.g. Volvo, Electric, Diesel)...",
                    key="predict_search_box",
                ).strip().lower()

                all_labels = _format_vehicle_options(filtered_df)
                matched_labels = [lbl for lbl in all_labels if search_query in lbl.lower()] if search_query else all_labels

                if not matched_labels:
                    st.warning("No vehicles match your search query.")
                    return

                selected_label = st.selectbox(
                    f"Select Vehicle ({len(matched_labels):,} available)",
                    matched_labels,
                    key="predict_vehicle_select",
                )
                idx = int(selected_label.split(":")[0])
                row = filtered_df.loc[idx]
                vehicle_name = row["Vehicle Name"] if "Vehicle Name" in filtered_df.columns else f"Vehicle #{idx}"
                engine_type_val = row["engine type"] if "engine type" in filtered_df.columns else "Unknown"
                top_speed = row.get("Top Speed (km/h)", 80.0)
                load_capacity = row.get("Load Capacity (tonnes)", 1.0)
                driving_behavior = row.get("Driving Behavior", "Standard")
                env_condition = row.get("Environmental Condition", "All Weather")
                actual = row["fuel consumption"] if "fuel consumption" in filtered_df.columns else None
                is_ev = is_electric_vehicle(engine_type_val)

                if not is_ev:
                    model_choice = st.selectbox(
                        "Prediction Model",
                        model_names,
                        index=default_idx,
                        key="predict_dataset_model",
                    )
                    predict_clicked = st.button(
                        "Predict Fuel Consumption",
                        type="primary",
                        use_container_width=True,
                        key="predict_dataset_btn",
                    )
                else:
                    model_choice = None
                    predict_clicked = False
            else:
                dataset_engines = (
                    sorted(full_df["engine type"].dropna().unique().tolist())
                    if "engine type" in full_df.columns
                    else ["Diesel", "Petrol", "CNG", "LPG", "Hybrid"]
                )
                if "Electric" not in dataset_engines:
                    dataset_engines.append("Electric")

                engine_type_val = st.selectbox("Engine Type", dataset_engines, key="manual_engine_select")
                is_ev = is_electric_vehicle(engine_type_val)

                c_spd, c_ld = st.columns(2)
                top_speed = c_spd.number_input("Top Speed (km/h)", min_value=10.0, max_value=350.0, value=90.0)
                load_capacity = c_ld.number_input("Load Capacity (tonnes)", min_value=0.0, max_value=200.0, value=2.5)

                behavior_options = (
                    sorted(full_df["Driving Behavior"].dropna().unique().tolist())
                    if "Driving Behavior" in full_df.columns
                    else ["Urban and Highway", "City Traffic"]
                )
                env_options = (
                    sorted(full_df["Environmental Condition"].dropna().unique().tolist())
                    if "Environmental Condition" in full_df.columns
                    else ["All Weather", "Moderate to Hot"]
                )

                driving_behavior = st.selectbox("Driving Behavior", behavior_options, key="manual_drv_select")
                env_condition = st.selectbox("Environmental Condition", env_options, key="manual_env_select")
                vehicle_name = "Custom Manual Vehicle"
                actual = None

                if not is_ev:
                    model_choice = st.selectbox(
                        "Prediction Model",
                        model_names,
                        index=default_idx,
                        key="predict_manual_model",
                    )
                    predict_clicked = st.button(
                        "Predict Fuel Consumption",
                        type="primary",
                        use_container_width=True,
                        key="predict_manual_btn",
                    )
                else:
                    model_choice = None
                    predict_clicked = False

    with col_out:
        with st.container(border=True):
            render_vehicle_spec_card(
                vehicle_name, engine_type_val, top_speed, load_capacity, driving_behavior, env_condition
            )

            if is_ev:
                st.warning("**Electric Vehicle Detected** — Fuel prediction is disabled because EVs do not consume fuel.")
                ev_kwh = estimate_ev_energy_kwh(top_speed, load_capacity, driving_behavior, env_condition)
                render_ev_prediction_card(ev_kwh, 10000.0 / ev_kwh)
            else:
                pipeline = trained_models.get(model_choice) if model_choice else None
                if not pipeline:
                    st.error(
                        "Fuel prediction model unavailable. If active filter is set solely to Electric, "
                        "switch the Fleet Filter in the sidebar to 'All' or a fuel engine type."
                    )
                else:
                    if entry_mode == "Manual Entry" and selected_engine != "All" and engine_type_val != selected_engine:
                        st.info(
                            f"Active fleet filter is **{selected_engine}**. Switch to **All** in the sidebar for multi-engine calibration."
                        )

                    if entry_mode == "Select from Dataset" or predict_clicked:
                        predicted = predict_single_vehicle(
                            pipeline,
                            filtered_df,
                            top_speed,
                            load_capacity,
                            engine_type_val,
                            driving_behavior,
                            env_condition,
                        )
                        if actual is not None and not pd.isna(actual):
                            render_fuel_prediction_card(
                                model_choice, predicted, "Recorded", f"{actual:.2f} L/100km"
                            )
                            comp_df = pd.DataFrame({
                                "Type": ["Recorded", "Predicted"],
                                "Fuel (L/100km)": [round(float(actual), 2), round(float(predicted), 2)],
                            })
                            comp_chart = style_altair_chart(
                                alt.Chart(comp_df)
                                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=56)
                                .encode(
                                    x=alt.X("Type:N", title=None),
                                    y=alt.Y("Fuel (L/100km):Q"),
                                    color=alt.Color(
                                        "Type:N",
                                        scale=alt.Scale(domain=["Recorded", "Predicted"], range=[EV_BLUE, PRIMARY_TEAL]),
                                        legend=None,
                                    ),
                                    tooltip=["Type", "Fuel (L/100km)"],
                                )
                                .properties(height=210, title="Recorded vs. Predicted Fuel Consumption")
                            )
                            st.altair_chart(comp_chart, use_container_width=True)
                        else:
                            render_fuel_prediction_card(model_choice, predicted, "Engine", engine_type_val)
                    else:
                        st.info("Configure specifications on the left and click **Predict Fuel Consumption**.")


def render_eda_tab(df):
    total_count = len(df)
    ev_count = int(df["engine type"].apply(is_electric_vehicle).sum()) if "engine type" in df.columns else 0
    fuel_count = total_count - ev_count
    avg_fuel = (
        df.loc[~df["engine type"].apply(is_electric_vehicle), "fuel consumption"].mean()
        if "fuel consumption" in df.columns and "engine type" in df.columns and fuel_count > 0
        else (df["fuel consumption"].mean() if "fuel consumption" in df.columns and total_count > 0 else 0.0)
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Fleet", f"{total_count:,}")
    k2.metric("Fuel Vehicles", f"{fuel_count:,}")
    k3.metric("Electric (EV)", f"{ev_count:,}")
    k4.metric("Avg Fuel Rate", f"{avg_fuel:.2f} L/100km" if fuel_count > 0 else "0.00 L (EV)")

    st.markdown("")

    if "engine type" in df.columns and total_count > 0:
        col_left, col_right = st.columns([1.15, 1.85])
        with col_left:
            with st.container(border=True):
                st.markdown("**Engine Type Composition**")
                eng_counts = df["engine type"].value_counts().reset_index()
                eng_counts.columns = ["Engine Type", "Count"]
                donut = style_altair_chart(
                    alt.Chart(eng_counts)
                    .mark_arc(innerRadius=54, outerRadius=96)
                    .encode(
                        theta=alt.Theta(field="Count", type="quantitative"),
                        color=alt.Color(
                            field="Engine Type",
                            type="nominal",
                            scale=alt.Scale(scheme="tableau10"),
                            legend=alt.Legend(orient="bottom", columns=2),
                        ),
                        tooltip=["Engine Type", "Count"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(donut, use_container_width=True)

        with col_right:
            with st.container(border=True):
                st.markdown("**Dataset Snapshot & Health**")
                with st.expander("View Filtered DataFrame", expanded=False):
                    st.dataframe(df, use_container_width=True, height=260)
                tab_stats, tab_types, tab_missing = st.tabs(["Summary Stats", "Data Types", "Missing Values"])
                with tab_stats:
                    st.dataframe(df.describe().round(2), use_container_width=True)
                with tab_types:
                    st.dataframe(df.dtypes.astype(str).rename("Dtype"), use_container_width=True)
                with tab_missing:
                    missing = df.isnull().sum()
                    if missing.sum() > 0:
                        st.dataframe(missing[missing > 0].rename("Missing Count"), use_container_width=True)
                    else:
                        st.success("Zero missing values detected across all columns.")
    else:
        with st.container(border=True):
            with st.expander("View Filtered DataFrame", expanded=False):
                st.dataframe(df, use_container_width=True)
            st.dataframe(df.describe().round(2), use_container_width=True)

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        cols_grid = st.columns(2)
        for i, col in enumerate(numeric_cols):
            with cols_grid[i % 2]:
                with st.container(border=True):
                    hist_df = df[[col]].dropna()
                    chart = style_altair_chart(
                        alt.Chart(hist_df)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=HIST_PALETTE[i % len(HIST_PALETTE)])
                        .encode(
                            x=alt.X(f"{col}:Q", bin=alt.Bin(maxbins=22), title=col),
                            y=alt.Y("count()", title="Vehicles"),
                            tooltip=[alt.Tooltip("count()", title="Vehicles")],
                        )
                        .properties(title=f"Distribution of {col}", height=235)
                    )
                    st.altair_chart(chart, use_container_width=True)

    present_iot = [c for c in IOT_COLUMNS if c in df.columns]
    if len(numeric_cols) > 1 or present_iot:
        c_corr, c_iot = st.columns([1.15, 1.25])
        if len(numeric_cols) > 1:
            with c_corr:
                with st.container(border=True):
                    st.markdown("**Feature Correlation Matrix**")
                    corr = df[numeric_cols].corr().round(2).reset_index().melt(id_vars="index")
                    corr.columns = ["Feature X", "Feature Y", "Correlation"]
                    base_heat = alt.Chart(corr).encode(
                        x=alt.X("Feature X:N", title=None, axis=alt.Axis(labelAngle=-20)),
                        y=alt.Y("Feature Y:N", title=None),
                    )
                    rects = base_heat.mark_rect(cornerRadius=4).encode(
                        color=alt.Color(
                            "Correlation:Q",
                            scale=alt.Scale(scheme="tealblues", domain=[-1, 1]),
                            legend=alt.Legend(orient="bottom", title="Correlation"),
                        ),
                        tooltip=["Feature X", "Feature Y", "Correlation"],
                    )
                    text = base_heat.mark_text(fontWeight="bold", fontSize=12).encode(
                        text=alt.Text("Correlation:Q", format=".2f"),
                        color=alt.condition(
                            alt.datum.Correlation > 0.25,
                            alt.value("#ffffff"),
                            alt.value("#0f172a"),
                        ),
                    )
                    st.altair_chart(
                        style_altair_chart((rects + text).properties(height=270)),
                        use_container_width=True,
                    )

        if present_iot:
            with c_iot:
                with st.container(border=True):
                    st.markdown("**IoT & Telemetry Hardware Coverage**")
                    iot_rows = []
                    for col in present_iot:
                        vc = df[col].astype(str).str.strip().value_counts()
                        for status, cnt in vc.items():
                            normalized = "Active / Installed" if status.lower() in {"installed", "available"} else "Not Installed"
                            iot_rows.append({"Device": col, "Status": normalized, "Raw Status": status, "Count": int(cnt)})
                    iot_df = pd.DataFrame(iot_rows)
                    iot_chart = style_altair_chart(
                        alt.Chart(iot_df)
                        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                        .encode(
                            y=alt.Y("Device:N", title=None),
                            x=alt.X("Count:Q", stack="normalize", axis=alt.Axis(format="%", title="Fleet Share")),
                            color=alt.Color(
                                "Status:N",
                                scale=alt.Scale(
                                    domain=["Active / Installed", "Not Installed"],
                                    range=[PRIMARY_TEAL, OTHER_MODEL_COLOR],
                                ),
                                legend=alt.Legend(orient="bottom", title=None),
                            ),
                            tooltip=["Device", "Raw Status", "Count"],
                        )
                        .properties(height=270)
                    )
                    st.altair_chart(iot_chart, use_container_width=True)


def render_ml_tab(df, df_name, trained_pipelines, df_results, predictions, best_model_name, importance_df):
    if "engine type" in df.columns and df["engine type"].apply(is_electric_vehicle).all():
        st.warning("**Fuel Consumption Prediction Not Applicable**")
        st.info(
            "The selected data consists entirely of **Electric Vehicles (EVs)**. "
            "Electric vehicles run on battery electricity and do not consume fuel (petrol/diesel/CNG/LPG). "
            "Therefore, fuel consumption prediction models cannot be trained or applied to them."
        )
        return

    if "engine type" in df.columns and df["engine type"].apply(is_electric_vehicle).any():
        ev_count = int(df["engine type"].apply(is_electric_vehicle).sum())
        st.info(
            f"**{ev_count} Electric Vehicle(s) excluded** from fuel consumption model training "
            "because EVs consume zero fossil fuel. Models are trained strictly on fuel-powered vehicles."
        )

    if not trained_pipelines:
        st.warning("Not enough samples to train ML models (need at least 5 non-null fuel vehicle rows).")
        return

    if best_model_name:
        best_row = df_results.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Model", best_model_name)
        m2.metric("Best R² Score", f"{best_row['R²']:.4f}")
        m3.metric("Best MAE", f"{best_row['MAE']:.4f} L/100km")
        m4.metric("Best RMSE", f"{best_row['RMSE']:.4f} L/100km")

    st.markdown("")
    col_tbl, col_bar = st.columns([1.15, 1.35])

    with col_tbl:
        with st.container(border=True):
            st.markdown("**Model Evaluation Leaderboard**")
            st.dataframe(df_results, use_container_width=True, hide_index=True)
            if best_model_name and best_model_name in trained_pipelines:
                model_bytes = serialize_pipeline(trained_pipelines[best_model_name])
                safe_name = best_model_name.lower().replace(" ", "_")
                st.download_button(
                    label=f"Download Best Model ({best_model_name}.joblib)",
                    data=model_bytes,
                    file_name=f"{safe_name}_fuel_pipeline.joblib",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

    with col_bar:
        with st.container(border=True):
            st.markdown("**Which Model Performs Better? (R² Score — Higher is Better)**")
            r2_df = df_results.copy()
            r2_df["Performance"] = np.where(r2_df["Model"] == best_model_name, "Best Model", "Other Models")
            r2_df["R2_Label"] = r2_df.apply(
                lambda r: f"{r['R²']:.4f} (Best)" if r["Model"] == best_model_name else f"{r['R²']:.4f}", axis=1
            )
            r2_min = min(0.0, float(r2_df["R²"].min()) - 0.05)

            bars = (
                alt.Chart(r2_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    y=alt.Y("Model:N", sort="-x", title=None),
                    x=alt.X("R²:Q", scale=alt.Scale(domain=[r2_min, 1.18]), title="R² Score"),
                    color=alt.Color(
                        "Performance:N",
                        scale=alt.Scale(
                            domain=["Best Model", "Other Models"],
                            range=[BEST_MODEL_COLOR, OTHER_MODEL_COLOR],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Model", "R²", "MAE", "RMSE", "Performance"],
                )
            )
            labels = (
                alt.Chart(r2_df)
                .mark_text(align="left", baseline="middle", dx=6, fontWeight="bold", color="#f1f5f9")
                .encode(
                    y=alt.Y("Model:N", sort="-x"),
                    x=alt.X("R²:Q"),
                    text="R2_Label:N",
                )
            )
            st.altair_chart(
                style_altair_chart((bars + labels).properties(height=235)),
                use_container_width=True,
            )

    c_mae, c_rmse = st.columns(2)
    with c_mae:
        with st.container(border=True):
            st.markdown("**Mean Absolute Error — MAE (Lower is Better)**")
            mae_df = df_results.copy()
            mae_df["Status"] = np.where(mae_df["MAE"] == mae_df["MAE"].min(), "Lowest Error", "Other")
            mae_chart = style_altair_chart(
                alt.Chart(mae_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Model:N", sort=alt.EncodingSortField(field="MAE", order="ascending"), title=None),
                    y=alt.Y("MAE:Q", title="MAE (L/100km)"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(domain=["Lowest Error", "Other"], range=[EV_BLUE, OTHER_MODEL_COLOR]),
                        legend=None,
                    ),
                    tooltip=["Model", "MAE"],
                )
                .properties(height=215)
            )
            st.altair_chart(mae_chart, use_container_width=True)

    with c_rmse:
        with st.container(border=True):
            st.markdown("**Root Mean Squared Error — RMSE (Lower is Better)**")
            rmse_df = df_results.copy()
            rmse_df["Status"] = np.where(rmse_df["RMSE"] == rmse_df["RMSE"].min(), "Lowest Error", "Other")
            rmse_chart = style_altair_chart(
                alt.Chart(rmse_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Model:N", sort=alt.EncodingSortField(field="RMSE", order="ascending"), title=None),
                    y=alt.Y("RMSE:Q", title="RMSE (L/100km)"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(domain=["Lowest Error", "Other"], range=[WARNING_AMBER, OTHER_MODEL_COLOR]),
                        legend=None,
                    ),
                    tooltip=["Model", "RMSE"],
                )
                .properties(height=215)
            )
            st.altair_chart(rmse_chart, use_container_width=True)

    c_imp, c_res = st.columns(2)
    with c_imp:
        with st.container(border=True):
            st.markdown(f"**Feature Importance ({best_model_name})**")
            if not importance_df.empty:
                imp_chart = style_altair_chart(
                    alt.Chart(importance_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color=PRIMARY_TEAL)
                    .encode(
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        x=alt.X("Importance (%):Q", title="Relative Importance (%)"),
                        tooltip=["Feature", "Importance (%)"],
                    )
                    .properties(height=230)
                )
                st.altair_chart(imp_chart, use_container_width=True)
            else:
                st.info("Feature importance unavailable for this model.")

    with c_res:
        with st.container(border=True):
            st.markdown(f"**Residual Error Distribution ({best_model_name})**")
            if best_model_name in predictions:
                y_t, y_p = predictions[best_model_name]
                res_df = pd.DataFrame({"Residual (Actual - Predicted)": np.round(y_t.values - y_p, 3)})
                res_chart = style_altair_chart(
                    alt.Chart(res_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=RESIDUAL_PURPLE)
                    .encode(
                        x=alt.X("Residual (Actual - Predicted):Q", bin=alt.Bin(maxbins=24)),
                        y=alt.Y("count()", title="Test Samples"),
                        tooltip=[alt.Tooltip("count()", title="Test Samples")],
                    )
                    .properties(height=230)
                )
                st.altair_chart(res_chart, use_container_width=True)

    scatter_cols = st.columns(2)
    for i, (name, (y_test_series, y_pred)) in enumerate(predictions.items()):
        with scatter_cols[i % 2]:
            with st.container(border=True):
                plot_df = pd.DataFrame({
                    "Actual": np.round(y_test_series.values, 2),
                    "Predicted": np.round(y_pred, 2),
                })
                if len(plot_df) > 400:
                    plot_df = plot_df.sample(400, random_state=42)

                min_v = float(min(plot_df["Actual"].min(), plot_df["Predicted"].min()))
                max_v = float(max(plot_df["Actual"].max(), plot_df["Predicted"].max()))
                diag_df = pd.DataFrame({"x": [min_v, max_v], "y": [min_v, max_v]})

                pts = (
                    alt.Chart(plot_df)
                    .mark_circle(size=45, opacity=0.7, color=PRIMARY_TEAL)
                    .encode(
                        x=alt.X("Actual:Q", title="Actual (L/100km)"),
                        y=alt.Y("Predicted:Q", title="Predicted (L/100km)"),
                        tooltip=["Actual", "Predicted"],
                    )
                )
                diag = (
                    alt.Chart(diag_df)
                    .mark_line(color=WARNING_AMBER, strokeDash=[5, 4], strokeWidth=2)
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    style_altair_chart((pts + diag).properties(title=name, height=250)),
                    use_container_width=True,
                )


def render_compare_and_trip_tab(full_df, trained_pipelines, best_model_name):
    if full_df.empty:
        st.info("No vehicles available in the dataset.")
        return

    with st.container(border=True):
        st.markdown("**Vehicle Comparison & Trip Cost Calculator**")
        c_dist, c_fuel, c_ev = st.columns(3)
        distance_km = c_dist.number_input("Trip Distance (km)", min_value=10.0, max_value=10000.0, value=250.0, step=10.0)
        fuel_price = c_fuel.number_input("Fuel Price (₹/L)", min_value=1.0, max_value=500.0, value=95.0, step=1.0)
        ev_tariff = c_ev.number_input("EV Electricity Tariff (₹/kWh)", min_value=1.0, max_value=100.0, value=8.0, step=0.5)

        vehicle_labels = _format_vehicle_options(full_df)
        default_a = next((idx for idx, lbl in enumerate(vehicle_labels) if "[Electric]" not in lbl), 0)
        default_b = next(
            (idx for idx, lbl in enumerate(vehicle_labels) if "[Electric]" in lbl),
            min(1, len(vehicle_labels) - 1),
        )

        col_a, col_b = st.columns(2)
        sel_a = col_a.selectbox("Vehicle A", vehicle_labels, index=default_a, key="cmp_veh_a")
        sel_b = col_b.selectbox("Vehicle B", vehicle_labels, index=default_b, key="cmp_veh_b")

        active_model = best_model_name if best_model_name in trained_pipelines else (
            next(iter(trained_pipelines)) if trained_pipelines else None
        )

        def _evaluate_row(label_str):
            idx = int(label_str.split(":")[0])
            row = full_df.loc[idx]
            name = row.get("Vehicle Name", f"Vehicle {idx}")
            eng = row.get("engine type", "Unknown")
            speed = row.get("Top Speed (km/h)", 80.0)
            load = row.get("Load Capacity (tonnes)", 1.0)
            drv = row.get("Driving Behavior", "Standard")
            env = row.get("Environmental Condition", "All Weather")

            if is_electric_vehicle(eng):
                rate = estimate_ev_energy_kwh(speed, load, drv, env)
            elif active_model:
                rate = predict_single_vehicle(trained_pipelines[active_model], full_df, speed, load, eng, drv, env)
            else:
                rate = float(row.get("fuel consumption", 0.0))

            metrics = calculate_trip_metrics(eng, rate, distance_km, fuel_price, ev_tariff)
            return name, eng, speed, load, rate, metrics

        name_a, eng_a, spd_a, ld_a, rate_a, met_a = _evaluate_row(sel_a)
        name_b, eng_b, spd_b, ld_b, rate_b, met_b = _evaluate_row(sel_b)

        with col_a:
            render_trip_summary_card(name_a, eng_a, distance_km, met_a)
        with col_b:
            render_trip_summary_card(name_b, eng_b, distance_km, met_b)

        cost_df = pd.DataFrame([
            {"Vehicle": f"A: {name_a}", "Trip Cost (₹)": met_a["trip_cost"], "Tailpipe CO₂ (kg)": met_a["co2_kg"]},
            {"Vehicle": f"B: {name_b}", "Trip Cost (₹)": met_b["trip_cost"], "Tailpipe CO₂ (kg)": met_b["co2_kg"]},
        ])

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            cost_chart = style_altair_chart(
                alt.Chart(cost_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=60)
                .encode(
                    x=alt.X("Vehicle:N", title=None),
                    y=alt.Y("Trip Cost (₹):Q"),
                    color=alt.Color("Vehicle:N", scale=alt.Scale(range=[PRIMARY_TEAL, EV_BLUE]), legend=None),
                    tooltip=["Vehicle", "Trip Cost (₹)"],
                )
                .properties(title="Trip Cost Comparison (₹)", height=220)
            )
            st.altair_chart(cost_chart, use_container_width=True)

        with c_chart2:
            co2_chart = style_altair_chart(
                alt.Chart(cost_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=60)
                .encode(
                    x=alt.X("Vehicle:N", title=None),
                    y=alt.Y("Tailpipe CO₂ (kg):Q"),
                    color=alt.Color("Vehicle:N", scale=alt.Scale(range=[WARNING_AMBER, BEST_MODEL_COLOR]), legend=None),
                    tooltip=["Vehicle", "Tailpipe CO₂ (kg)"],
                )
                .properties(title="Tailpipe CO₂ Emissions (kg)", height=220)
            )
            st.altair_chart(co2_chart, use_container_width=True)

        comp_table = pd.DataFrame({
            "Attribute": [
                "Engine Type",
                "Top Speed (km/h)",
                "Load Capacity (tonnes)",
                "Fuel Consumption (L/100km)",
                "EV Electricity (kWh/100km)",
                f"Trip Cost ({distance_km:.0f} km)",
                f"Tailpipe CO₂ ({distance_km:.0f} km)",
            ],
            f"Vehicle A ({name_a})": [
                str(eng_a),
                str(spd_a),
                str(ld_a),
                "N/A (Electric)" if met_a["is_ev"] else f"{rate_a:.2f}",
                f"{rate_a:.2f}" if met_a["is_ev"] else "N/A",
                f"₹{met_a['trip_cost']:,.2f}",
                f"{met_a['co2_kg']:,.2f} kg",
            ],
            f"Vehicle B ({name_b})": [
                str(eng_b),
                str(spd_b),
                str(ld_b),
                "N/A (Electric)" if met_b["is_ev"] else f"{rate_b:.2f}",
                f"{rate_b:.2f}" if met_b["is_ev"] else "N/A",
                f"₹{met_b['trip_cost']:,.2f}",
                f"{met_b['co2_kg']:,.2f} kg",
            ],
        })
        st.dataframe(comp_table, use_container_width=True, hide_index=True)


def render_ev_and_batch_tab(df, trained_pipelines, best_model_name):
    if "engine type" in df.columns:
        ev_df = df[df["engine type"].apply(is_electric_vehicle)].copy()
        with st.container(border=True):
            st.markdown("**Electric Vehicle Fleet Summary (Electricity Only)**")
            if not ev_df.empty:
                ev_df["Est. Energy (kWh/100km)"] = ev_df.apply(
                    lambda r: round(
                        estimate_ev_energy_kwh(
                            r.get("Top Speed (km/h)", 80),
                            r.get("Load Capacity (tonnes)", 1),
                            r.get("Driving Behavior", "Standard"),
                            r.get("Environmental Condition", "All Weather"),
                        ),
                        2,
                    ),
                    axis=1,
                )
                ev_df["Est. Range per 100 kWh (km)"] = np.round(10000.0 / ev_df["Est. Energy (kWh/100km)"], 1)
                ev_df["Fuel Consumption"] = "N/A (Electric Vehicle)"

                e1, e2, e3, e4 = st.columns(4)
                e1.metric("EV Fleet Count", f"{len(ev_df):,}")
                e2.metric("Fuel Consumed", "0.00 L (N/A)")
                e3.metric("Avg EV Energy", f"{ev_df['Est. Energy (kWh/100km)'].mean():.1f} kWh/100km")
                e4.metric("Avg 100 kWh Range", f"{ev_df['Est. Range per 100 kWh (km)'].mean():.0f} km")

                display_cols = [
                    c
                    for c in [
                        "Vehicle Name",
                        "engine type",
                        "Top Speed (km/h)",
                        "Load Capacity (tonnes)",
                        "Fuel Consumption",
                        "Est. Energy (kWh/100km)",
                        "Est. Range per 100 kWh (km)",
                    ]
                    if c in ev_df.columns
                ]
                st.dataframe(ev_df[display_cols].head(30), use_container_width=True, hide_index=True)
            else:
                st.info("No Electric Vehicles present in the current dataset/filter.")

    st.markdown("")
    with st.container(border=True):
        st.markdown("**Batch Prediction & CSV Export**")
        if not trained_pipelines:
            st.warning(
                "Batch fuel prediction is unavailable because no fuel-powered models are trained "
                "(e.g., if the active filter is set solely to Electric Vehicles)."
            )
            return

        model_names = list(trained_pipelines.keys())
        default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0
        c_sel, c_btn = st.columns([2, 1])
        with c_sel:
            batch_model_name = st.selectbox(
                "Select Model for Batch Prediction",
                model_names,
                index=default_idx,
                key="batch_model_select",
            )
        with c_btn:
            render_vertical_spacer("1.75rem")
            run_batch = st.button("Run Batch Prediction", use_container_width=True)

        if run_batch:
            export_df = df.copy()
            pipeline = trained_pipelines[batch_model_name]

            ev_mask = (
                export_df["engine type"].apply(is_electric_vehicle)
                if "engine type" in export_df.columns
                else pd.Series(False, index=export_df.index)
            )

            feature_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"] + [
                c for c in ["engine type", "Driving Behavior", "Environmental Condition"] if c in export_df.columns
            ]

            predicted_col = pd.Series("N/A (Electric Vehicle)", index=export_df.index, dtype=object)
            non_ev_idx = export_df.index[~ev_mask]
            if len(non_ev_idx) > 0:
                valid_X = export_df.loc[non_ev_idx, feature_cols].dropna()
                if not valid_X.empty:
                    preds = np.round(pipeline.predict(valid_X), 2)
                    predicted_col.loc[valid_X.index] = preds.astype(str)

            export_df["Predicted Fuel Consumption (L/100km)"] = predicted_col

            if ev_mask.any():
                export_df["Estimated EV Energy (kWh/100km)"] = np.where(
                    ev_mask,
                    export_df.apply(
                        lambda r: round(
                            estimate_ev_energy_kwh(
                                r.get("Top Speed (km/h)", 80),
                                r.get("Load Capacity (tonnes)", 1),
                                r.get("Driving Behavior", "Standard"),
                                r.get("Environmental Condition", "All Weather"),
                            ),
                            2,
                        ),
                        axis=1,
                    ),
                    "N/A (Fuel Vehicle)",
                )

            st.success(
                f"Generated predictions for {len(export_df):,} rows using **{batch_model_name}** "
                "(Electric vehicles marked `N/A (Electric Vehicle)` for fuel)."
            )
            st.dataframe(export_df.head(50), use_container_width=True, hide_index=True)

            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="vehicle_fuel_predictions.csv",
                mime="text/csv",
            )


# ----------------------------------
# Sidebar: Dataset & Global Filter
# ----------------------------------
possible_dirs = [
    os.path.join(SCRIPT_DIR, "..", "dataset"),
    os.path.join(SCRIPT_DIR, "dataset"),
    os.path.join(os.getcwd(), "fuelconsumptionapp", "dataset"),
    os.path.join(os.getcwd(), "dataset"),
]
data_folder = next(
    (d for d in possible_dirs if os.path.isdir(d) and glob.glob(os.path.join(d, "*.csv"))),
    os.path.join(SCRIPT_DIR, "..", "dataset"),
)
csv_files = glob.glob(os.path.join(data_folder, "*.csv"))

render_sidebar_label("1. Dataset Source")
source_mode = st.sidebar.radio("Choose Source", ["Built-in Datasets", "Upload Custom CSV"], horizontal=True)

raw_df = pd.DataFrame()
selected_dataset = None

if source_mode == "Built-in Datasets":
    if not csv_files:
        st.error("No CSV files found in the dataset folder!")
    else:
        dataset_options = {os.path.basename(f): f for f in sorted(csv_files)}
        selected_dataset = st.sidebar.selectbox("Select Dataset", list(dataset_options.keys()))
        raw_df = load_csv_from_path(dataset_options[selected_dataset])
else:
    uploaded = st.sidebar.file_uploader("Upload a Vehicle CSV", type=["csv"])
    if uploaded is not None:
        selected_dataset = uploaded.name
        raw_df = load_csv_from_bytes(uploaded.getvalue())
    else:
        st.info("Upload a CSV file in the sidebar (or switch back to Built-in Datasets) to begin.")

trained_models = {}
df_results = pd.DataFrame()
predictions = {}
best_model_name = None
importance_df = pd.DataFrame()
filtered_df = pd.DataFrame()
full_df = pd.DataFrame()
selected_engine = "All"

if not raw_df.empty:
    full_df = get_prepared_dataframe(raw_df)

    if "engine type" in full_df.columns:
        render_sidebar_label("2. Fleet Filter")
        engine_options = sorted(full_df["engine type"].dropna().unique().tolist())
        engine_options.insert(0, "All")
        selected_engine = st.sidebar.selectbox("Filter by Engine Type", engine_options)
        filtered_df = full_df[full_df["engine type"] == selected_engine] if selected_engine != "All" else full_df
    else:
        filtered_df = full_df

    required_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"]
    has_required = all(c in filtered_df.columns for c in required_cols)
    if has_required and "fuel consumption" in filtered_df.columns:
        ev_mask = (
            filtered_df["engine type"].apply(is_electric_vehicle)
            if "engine type" in filtered_df.columns
            else pd.Series(False, index=filtered_df.index)
        )
        df_train = filtered_df[~ev_mask].copy()
        if not df_train.empty:
            num_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"]
            cat_cols = [
                c for c in ["engine type", "Driving Behavior", "Environmental Condition"] if c in df_train.columns
            ]
            cache_key = hashlib.md5(
                f"{selected_dataset}|{selected_engine}|{len(df_train)}|{df_train['fuel consumption'].sum():.4f}".encode()
            ).hexdigest()
            trained_models, df_results, predictions, best_model_name, importance_df = get_trained_pipelines(
                cache_key, df_train, num_cols, cat_cols
            )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Active rows: **{len(filtered_df):,}** / {len(full_df):,}\n\n"
        "Electric vehicles are automatically excluded from fuel prediction."
    )

    render_hero_banner(selected_dataset, selected_engine, best_model_name)

    tab_pred, tab_eda, tab_ml, tab_cmp, tab_ev = st.tabs([
        "Predict",
        "Data & EDA",
        "Model Performance",
        "Compare & Trip Cost",
        "EV & Batch Export",
    ])

    with tab_pred:
        render_predict_tab(full_df, filtered_df, selected_engine, trained_models, best_model_name)

    with tab_eda:
        render_eda_tab(filtered_df)

    with tab_ml:
        if not has_required:
            st.error(f"Missing required columns in {selected_dataset}: {[c for c in required_cols if c not in filtered_df.columns]}")
        else:
            render_ml_tab(
                filtered_df,
                selected_dataset,
                trained_models,
                df_results,
                predictions,
                best_model_name,
                importance_df,
            )

    with tab_cmp:
        render_compare_and_trip_tab(full_df, trained_models, best_model_name)

    with tab_ev:
        render_ev_and_batch_tab(filtered_df, trained_models, best_model_name)
