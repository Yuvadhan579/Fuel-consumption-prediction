# Fuel Consumption Analysis & Prediction for Commercial Vehicles

A machine learning application and interactive Streamlit dashboard built to analyze vehicle attributes, compare regression models, and predict fuel consumption for commercial vehicles.

## ✨ Features

- **Data Preprocessing & EDA:** Automated cleaning, feature engineering, and visual exploratory data analysis using Matplotlib and Seaborn.
- **Multi-Model Benchmarking:** Side-by-side training and performance comparison across four regression algorithms.
- **Real-Time Fuel Prediction:** Interactive parameter inputs to estimate fuel efficiency and consumption for commercial vehicles.
- **Streamlit Dashboard:** Clean web interface for exploring dataset trends and testing model predictions locally.

## 🤖 Models Implemented

| Model | Role |
| :--- | :--- |
| **Linear Regression** | Baseline linear modeling for feature-to-consumption relationships |
| **Decision Tree Regressor** | Non-linear rule-based splitting across vehicle specifications |
| **Random Forest Regressor** | Ensemble bagging for reduced variance and improved accuracy |
| **Gradient Boosting Regressor** | Sequential boosting to minimize prediction residuals |

## 🛠️ Technologies Used

- **Language:** Python 3
- **Data Manipulation:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`
- **Visualization:** `matplotlib`, `seaborn`
- **Web Framework:** `streamlit`

## 📂 Project Structure

```text
Fuel-consumption-prediction/
├── fuelconsumptionapp/   # Application source code, models, and Streamlit app
└── README.md             # Project documentation
