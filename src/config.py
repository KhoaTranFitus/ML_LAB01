"""Shared configuration: paths, constants and column names."""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / "fuel_clean.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CLEANING_LOG_FILE = RESULTS_DIR / "cleaning_log.csv"

# ---- Experiment settings (do NOT change) ----
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---- Data (D1, D2) ----
DATA_URL = "https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64"
RAW_COMBINED_FILE = RAW_DIR / "my2015-2024-fuel-consumption-ratings.csv"
RAW_2025_FILE = RAW_DIR / "my2025-fuel-consumption-ratings.csv"
YEARS = [2021, 2022, 2023, 2024, 2025]

# ---- Column names (canonical schema, snake_case) ----
TARGET = "comb_l100"

# Columns dropped because they leak information about the target
LEAKAGE_COLS = [
    "city_l100",
    "hwy_l100",
    "comb_mpg",
    "co2_gkm",
    "co2_rating",
    "smog_rating",
]

# Lookup-only columns, not used by the models
ID_COLS = ["make", "model"]
