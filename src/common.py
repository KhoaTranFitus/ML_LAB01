"""Hàm dùng chung cho cả nhóm. Mọi model PHẢI dùng các hàm này
để kết quả so sánh được với nhau.

Người phụ trách: [Tên]
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config


# Header gốc (đã bỏ khoảng trắng thừa, viết thường) -> tên cột chuẩn
COLUMN_MAP = {
    "model year": "model_year",
    "make": "make",
    "model": "model",
    "vehicle class": "vehicle_class",
    "engine size (l)": "engine_size_l",
    "cylinders": "cylinders",
    "transmission": "transmission",
    "fuel type": "fuel_type",
    "city (l/100 km)": "city_l100",
    "highway (l/100 km)": "hwy_l100",
    "combined (l/100 km)": "comb_l100",
    "combined (mpg)": "comb_mpg",
    "co2 emissions (g/km)": "co2_gkm",
    "co2 rating": "co2_rating",
    "smog rating": "smog_rating",
}
SCHEMA = list(COLUMN_MAP.values())
NUMERIC_COLS = [
    "model_year", "engine_size_l", "cylinders", "city_l100", "hwy_l100",
    "comb_l100", "comb_mpg", "co2_gkm", "co2_rating", "smog_rating",
]
TEXT_COLS = ["make", "model", "vehicle_class", "transmission", "fuel_type"]
ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]


def _say(*args) -> None:
    """print() không bị lỗi khi console Windows không hiển thị được tiếng Việt."""
    text = " ".join(str(a) for a in args)
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding))


def read_text(path: Path) -> tuple:
    """Đọc file dạng text, thử lần lượt các encoding. Trả về (nội dung, encoding)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Thiếu file dữ liệu: {path} — tải tại: {config.DATA_URL}"
        )
    raw = path.read_bytes()
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Không đọc được file {path}. Tải lại tại: {config.DATA_URL}")


def _clean_text(series: pd.Series) -> pd.Series:
    """Bỏ khoảng trắng thừa; chuỗi rỗng -> NA."""
    out = series.str.replace(r"\s+", " ", regex=True).str.strip()
    return out.mask(out == "")


def read_raw_file(path: Path) -> pd.DataFrame:
    """Đọc một file CSV gốc và đưa về schema chuẩn.

    Tự tìm dòng header (bỏ qua dòng tiêu đề / chú thích phía trên, nếu có).
    """
    text, _ = read_text(path)
    lines = text.splitlines()
    header_row = next(
        (i for i, line in enumerate(lines)
         if "make" in line.lower() and "model" in line.lower() and line.count(",") >= 5),
        None,
    )
    if header_row is None:
        raise ValueError(f"Không tìm thấy dòng header trong {path}")
    df = pd.read_csv(io.StringIO("\n".join(lines[header_row:])), dtype=str)
    df.columns = [COLUMN_MAP.get(" ".join(c.split()).lower(), c) for c in df.columns]

    if "model_year" not in df.columns and path == config.RAW_2025_FILE:
        df["model_year"] = "2025"
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"File {path.name} thiếu cột: {missing}")
    df = df[SCHEMA].copy()

    for col in TEXT_COLS:
        df[col] = _clean_text(df[col])
    # Tên mẫu "Coupé": file 2025 giữ chữ é, file 2015–2024 đã mất chữ é ("Coup ")
    df["model"] = (
        df["model"].str.replace("é", "e", regex=False)
        .str.replace(r"\bCoup\b", "Coupe", regex=True)
    )
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_raw() -> pd.DataFrame:
    """Đọc 2 file trong data/raw/, lọc các năm config.YEARS và ghép lại."""
    older = read_raw_file(config.RAW_COMBINED_FILE)
    older = older[older["model_year"].isin([y for y in config.YEARS if y <= 2024])]
    newest = read_raw_file(config.RAW_2025_FILE)
    # Phòng trường hợp file 2025 không có giá trị năm
    newest["model_year"] = newest["model_year"].fillna(2025)
    newest = newest[newest["model_year"] == 2025]
    df = pd.concat([older, newest], ignore_index=True)
    df["model_year"] = df["model_year"].astype(int)
    return df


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
