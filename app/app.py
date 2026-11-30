"""Ứng dụng dự đoán mức tiêu hao nhiên liệu.

Chạy:  streamlit run app/app.py
Người phụ trách: [Tên]
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title="Dự đoán tiêu hao nhiên liệu", layout="wide")
st.title("Dự đoán mức tiêu hao nhiên liệu ô tô")

# ---- Khối 1: Nhập thông số xe ----
st.sidebar.header("Thông số xe")
# TODO: slider / selectbox cho engine size, cylinders, trans_type, gears,
#       fuel type, vehicle group, model year

# ---- Khối 2: Kết quả dự đoán ----
# TODO: load config.MODELS_DIR / "best_model.pkl" bằng joblib,
#       dự đoán, hiển thị L/100 km (st.metric) + chi phí xăng ước tính / 100 km

# ---- Khối 3: Biểu đồ ----
# TODO: scatter engine size vs tiêu hao từ dữ liệu, đánh dấu điểm người dùng nhập

# ---- Khối 4: Hiệu năng model ----
# TODO: đọc config.RESULTS_DIR / "comparison.csv" và hiển thị bảng MAE, RMSE, R²
