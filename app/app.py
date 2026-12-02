"""Fuel consumption prediction app.

Run:  streamlit run app/app.py
Owner: [Name]
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title="Fuel Consumption Prediction", layout="wide")
st.title("Car Fuel Consumption Prediction")

# ---- Block 1: vehicle specification input ----
st.sidebar.header("Vehicle specifications")
# TODO: sliders / selectboxes for engine size, cylinders, trans_type, gears,
#       fuel type, vehicle group, model year

# ---- Block 2: prediction result ----
# TODO: load config.MODELS_DIR / "best_model.pkl" with joblib,
#       predict, show L/100 km (st.metric) + estimated fuel cost per 100 km

# ---- Block 3: charts ----
# TODO: scatter of engine size vs consumption from the data, highlighting the user's input

# ---- Block 4: model performance ----
# TODO: read config.RESULTS_DIR / "comparison.csv" and show the MAE, RMSE and R² table
