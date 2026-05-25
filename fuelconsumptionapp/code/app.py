import os
import glob
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Fuel Consumption Prediction", layout="wide")
st.title("Fuel Consumption Prediction App")

# Global models dictionary
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=100)
}

# ----------------------------------
# Helper function to load CSV files
# ----------------------------------
@st.cache_data(show_spinner=False)
def load_csv(filepath):
    return pd.read_csv(filepath)

# ----------------------------------
# EDA Function
# ----------------------------------
def run_eda(df, df_name):
    st.subheader(f"EDA for {df_name}")
    st.write("**Shape of the DataFrame:**", df.shape)
    st.write("**Data Types:**")
    st.write(df.dtypes)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        st.write("**Missing Values:**")
        st.write(missing[missing > 0])
    else:
        st.write("No missing values found.")
    st.write("**Summary Statistics:**")
    st.write(df.describe())
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        st.write("**Histograms:**")
        fig, ax = plt.subplots(len(numeric_cols), 1, figsize=(8, 4 * len(numeric_cols)))
        if len(numeric_cols) == 1:
            ax = [ax]
        for i, col in enumerate(numeric_cols):
            ax[i].hist(df[col].dropna(), bins=20, color='skyblue', edgecolor='black')
            ax[i].set_title(f"Histogram of {col}")
        st.pyplot(fig)
    if len(numeric_cols) > 1:
        st.write("**Correlation Heatmap:**")
        corr = df[numeric_cols].corr()
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax2)
        st.pyplot(fig2)

def run_ml_models(df, df_name):
    st.subheader(f"ML Models for {df_name}")
    required_cols = ["Top Speed (km/h)", "Load Capacity (tonnes)"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns in {df_name}: {missing_cols}")
        return {}

    if "fuel consumption" not in df.columns:
        st.info("'fuel consumption' column not found. Generating synthetic target...")
        np.random.seed(42)
        noise = np.random.normal(0, 1, df.shape[0])
        df["fuel consumption"] = 0.05 * df["Top Speed (km/h)"] + 0.1 * df["Load Capacity (tonnes)"] + noise

    X = df[["Top Speed (km/h)", "Load Capacity (tonnes)", "Driving Behavior", "Environmental Condition"]].dropna()
    y = df.loc[X.index, "fuel consumption"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    trained_models_dict = {}
    results = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models_dict[name] = model
        y_pred = model.predict(X_test)
        results.append({
            "Model": name,
            "MSE": mean_squared_error(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R²": r2_score(y_test, y_pred)
        })
        predictions[name] = (y_test, y_pred)

    st.write("### Evaluation Metrics")
    df_results = pd.DataFrame(results)
    st.dataframe(df_results)

    st.write("### Actual vs. Predicted Fuel Consumption")
    for name, (y_test_series, y_pred) in predictions.items():
        fig, ax = plt.subplots()
        ax.scatter(y_test_series, y_pred, alpha=0.7, color='teal', edgecolors='k')
        ax.plot([y_test_series.min(), y_test_series.max()], [y_test_series.min(), y_test_series.max()], 'r--', lw=2)
        ax.set_xlabel("Actual Fuel Consumption")
        ax.set_ylabel("Predicted Fuel Consumption")
        ax.set_title(name)
        st.pyplot(fig)

    st.write("### R² Score Comparison")
    fig_bar, ax_bar = plt.subplots()
    ax_bar.bar(df_results["Model"], df_results["R²"], color='salmon')
    ax_bar.set_ylim(0, 1)
    ax_bar.set_ylabel("R² Score")
    ax_bar.set_title("R² Score Comparison")
    st.pyplot(fig_bar)

    return trained_models_dict

# Load dataset
data_folder = os.path.join("..", "dataset")
csv_files = glob.glob(os.path.join(data_folder, "*.csv"))

trained_models = {}  # Global variable to hold trained models
df = pd.DataFrame()  # Placeholder

if not csv_files:
    st.error("No CSV files found in the dataset folder!")
else:
    st.sidebar.header("Datasets")
    dataset_options = {os.path.basename(f): f for f in csv_files}
    selected_dataset = st.sidebar.selectbox("Select a CSV file", list(dataset_options.keys()))
    
    df = load_csv(dataset_options[selected_dataset])

    # Label Encoding Driving Behavior and Environmental Condition if available
    if "Driving Behavior" in df.columns and "Environmental Condition" in df.columns:
        le_behavior = LabelEncoder()
        le_environment = LabelEncoder()
        df["Driving Behavior"] = le_behavior.fit_transform(df["Driving Behavior"].astype(str))
        df["Environmental Condition"] = le_environment.fit_transform(df["Environmental Condition"].astype(str))


    st.header(f"Data Overview: {selected_dataset}")
    with st.expander("View DataFrame"):
        st.dataframe(df)

    if "engine type" not in df.columns and "Engine Type" in df.columns:
        df.rename(columns={"Engine Type": "engine type"}, inplace=True)
    if "engine type" in df.columns:
        df["engine type"] = df["engine type"].astype(str).str.strip()
        engine_options = sorted(df["engine type"].dropna().unique().tolist())
        engine_options.insert(0, "All")
        selected_engine = st.sidebar.selectbox("Filter by Engine Type", engine_options)
        st.write(f"Selected Engine Type: **{selected_engine}**")
        if selected_engine != "All":
            df = df[df["engine type"] == selected_engine]
            st.write(f"Filtered data by engine type: **{selected_engine}**")

    st.markdown("---")
    run_eda(df, selected_dataset)
    st.markdown("---")
    trained_models = run_ml_models(df, selected_dataset)
    st.markdown("---")

# ----------------------------------
# Sidebar: Single Vehicle Prediction
# ----------------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("Single Vehicle Prediction")

if not df.empty:
    st.sidebar.markdown("**Step 1: Choose Index from Dataset or Select Manual Entry**")
    options = df.index.tolist()
    index_options = [f"{i}: {df.loc[i, 'Top Speed (km/h)']} km/h, {df.loc[i, 'Load Capacity (tonnes)']} t" for i in options]
    index_options.insert(0, "Manual Entry")
    selected = st.sidebar.selectbox("Select a Vehicle", index_options)

    prediction_plot_area = st.sidebar.empty()  # Placeholder for graph

    if selected != "Manual Entry":
        idx = int(selected.split(":")[0])
        top_speed = df.loc[idx, "Top Speed (km/h)"]
        load_capacity = df.loc[idx, "Load Capacity (tonnes)"]
        driving_behavior = df.loc[idx, "Driving Behavior"]
        env_condition = df.loc[idx, "Environmental Condition"]
        actual = df.loc[idx, "fuel consumption"] if "fuel consumption" in df.columns else None

        st.sidebar.write(f"Top Speed: **{top_speed} km/h**")
        st.sidebar.write(f"Load Capacity: **{load_capacity} tonnes**")
        if actual is not None:
            st.sidebar.write(f"Actual Fuel Consumption: **{actual:.2f}**")

        model_choice = st.sidebar.selectbox("Model", list(models.keys()))
        if st.sidebar.button("Predict Fuel Consumption"):
            input_data = np.array([[top_speed, load_capacity, driving_behavior, env_condition]])
            model = trained_models.get(model_choice)
            if model:
                predicted = model.predict(input_data)[0]
                st.sidebar.success(f"Predicted Fuel Consumption: {predicted:.2f}")

                # Plot Actual vs Predicted
                fig, ax = plt.subplots()
                bars = ['Actual', 'Predicted']
                values = [actual if actual is not None else 0, predicted]
                colors = ['skyblue', 'salmon']
                ax.bar(bars, values, color=colors)
                ax.set_ylabel("Fuel Consumption")
                ax.set_title(f"{model_choice} Prediction")
                prediction_plot_area.pyplot(fig)
            else:
                st.sidebar.error("Model not available. Please run the model training above first.")
    else:
        top_speed = st.sidebar.number_input("Enter Top Speed (km/h)", value=100.0)
        load_capacity = st.sidebar.number_input("Enter Load Capacity (tonnes)", value=1.0)
        driving_behavior = st.sidebar.number_input("Driving Behavior (Encoded)", min_value=0, value=0)
        env_condition = st.sidebar.number_input("Environmental Condition (Encoded)", min_value=0, value=0)
        model_choice = st.sidebar.selectbox("Model", list(models.keys()))

        if st.sidebar.button("Predict Fuel Consumption (Manual)"):
            input_data = np.array([[top_speed, load_capacity, driving_behavior, env_condition]])
            model = trained_models.get(model_choice)
            if model:
                predicted = model.predict(input_data)[0]
                st.sidebar.success(f"Predicted Fuel Consumption: {predicted:.2f}")

                # Plot only the predicted value
                fig, ax = plt.subplots()
                ax.bar(["Predicted"], [predicted], color='salmon')
                ax.set_ylabel("Fuel Consumption")
                ax.set_title(f"{model_choice} Prediction (Manual Input)")
                prediction_plot_area.pyplot(fig)
            else:
                st.sidebar.error("Model not available. Please run the model training above first.")

# Responsive sidebar on small screens
st.markdown("<style>@media (max-width: 600px) {.stSidebar { width: 100% !important; }}</style>", unsafe_allow_html=True)
