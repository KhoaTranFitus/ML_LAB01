"""Cấu hình dùng chung cho cả nhóm: đường dẫn, hằng số, tên cột."""
from pathlib import Path

# ---- Đường dẫn ----
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "fuel_clean.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---- Thiết lập thí nghiệm (KHÔNG ai được tự đổi) ----
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---- Tên cột (kiểm tra lại với header thật của file CSV) ----
TARGET = "Combined (L/100 km)"

# Cột bị loại vì rò rỉ thông tin từ target
LEAKAGE_COLS = [
    "City (L/100 km)",
    "Highway (L/100 km)",
    "Combined (mpg)",
    "CO2 emissions (g/km)",
    "CO2 rating",
    "Smog rating",
]

# Cột chỉ để tra cứu, không đưa vào model
ID_COLS = ["Make", "Model"]
