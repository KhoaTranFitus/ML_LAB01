"""Hàm dùng chung cho cả nhóm. Mọi model PHẢI dùng các hàm này
để kết quả so sánh được với nhau.

Người phụ trách: [Tên]
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


def load_raw() -> pd.DataFrame:
    """Đọc tất cả file CSV trong data/raw/, ghép lại, thêm cột năm.

    TODO:
    - Kiểm tra encoding (file của Canada có thể cần encoding='latin-1').
    - Kiểm tra header từng năm có giống nhau không, đổi tên cột cho thống nhất.
    - Bỏ các dòng chú thích / dòng trống ở cuối file (nếu có).
    """
    raise NotImplementedError


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch dữ liệu dùng chung.

    TODO:
    - Bỏ các cột trong config.LEAKAGE_COLS.
    - Xử lý giá trị thiếu, xóa dòng trùng.
    - Gọi các hàm trong src/features.py.
    - Lưu kết quả ra config.PROCESSED_FILE.
    """
    raise NotImplementedError


def split(df: pd.DataFrame):
    """Chia train/test DUY NHẤT một cách cho cả nhóm."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def evaluate(y_true, y_pred, model_name: str) -> dict:
    """Tính MAE, MSE, RMSE, R² trên cùng đơn vị L/100 km.
    Model dự đoán log(target) phải đổi về L/100 km (np.exp) TRƯỚC khi gọi hàm này.
    """
    mse = mean_squared_error(y_true, y_pred)
    return {
        "model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }
