"""Shared helpers for the whole team. Every model MUST use these functions
so that results are comparable.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config, features


# Original header (trimmed, lower-case) -> canonical column name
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
MISSING_THRESHOLD = 0.01    # drop rows if < 1% are missing, otherwise impute
RARE_FUELS = ["E", "N"]     # rare fuel types checked against the threshold
RARE_FUEL_THRESHOLD = 0.01  # drop a rare fuel type if it has < 1% of rows


def _say(*args) -> None:
    """print() that does not fail when a Windows console cannot display some characters."""
    text = " ".join(str(a) for a in args)
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding))


def read_text(path: Path) -> tuple:
    """Read a text file, trying each encoding in turn. Returns (content, encoding)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing data file: {path} - download it from: {config.DATA_URL}"
        )
    raw = path.read_bytes()
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot read file {path}. Download it again from: {config.DATA_URL}")


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip extra whitespace; empty strings -> NA."""
    out = series.str.replace(r"\s+", " ", regex=True).str.strip()
    return out.mask(out == "")


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one raw CSV file and convert it to the canonical schema.

    Finds the header row automatically (skipping any title / footnote rows above it).
    """
    text, _ = read_text(path)
    lines = text.splitlines()
    header_row = next(
        (i for i, line in enumerate(lines)
         if "make" in line.lower() and "model" in line.lower() and line.count(",") >= 5),
        None,
    )
    if header_row is None:
        raise ValueError(f"Header row not found in {path}")
    df = pd.read_csv(io.StringIO("\n".join(lines[header_row:])), dtype=str)
    df.columns = [COLUMN_MAP.get(" ".join(c.split()).lower(), c) for c in df.columns]

    if "model_year" not in df.columns and path == config.RAW_2025_FILE:
        df["model_year"] = "2025"
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"File {path.name} is missing columns: {missing}")
    df = df[SCHEMA].copy()

    for col in TEXT_COLS:
        df[col] = _clean_text(df[col])
    # Model name "Coupé": the 2025 file keeps the é, the 2015-2024 file lost it ("Coup ")
    df["model"] = (
        df["model"].str.replace("é", "e", regex=False)
        .str.replace(r"\bCoup\b", "Coupe", regex=True)
    )
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_raw() -> pd.DataFrame:
    """Read the two files in data/raw/, keep the years in config.YEARS and concatenate them."""
    older = read_raw_file(config.RAW_COMBINED_FILE)
    older = older[older["model_year"].isin([y for y in config.YEARS if y <= 2024])]
    newest = read_raw_file(config.RAW_2025_FILE)
    # In case the 2025 file has no year values
    newest["model_year"] = newest["model_year"].fillna(2025)
    newest = newest[newest["model_year"] == 2025]
    df = pd.concat([older, newest], ignore_index=True)
    df["model_year"] = df["model_year"].astype(int)
    return df


def preprocess(df: pd.DataFrame, save: bool = True, return_log: bool = False):
    """Shared data cleaning (takes the result of load_raw()).

    Returns the cleaned DataFrame; with return_log=True returns (df, log).
    save=True: writes config.PROCESSED_FILE and config.CLEANING_LOG_FILE.
    """
    log = []

    def record(step, decision, before, data, note=""):
        log.append({
            "step": step, "decision": decision,
            "rows_before": before, "rows_after": len(data),
            "rows_removed": before - len(data),
            "cols_after": data.shape[1], "note": note,
        })

    df = df.copy()

    # 1. Blank and leftover footnote rows (no year / make / model)
    n = len(df)
    year = pd.to_numeric(df["model_year"], errors="coerce")
    df = df[year.notna() & df["make"].notna() & df["model"].notna()].copy()
    record("1. Drop blank / footnote rows", "-", n, df)

    # 2. Coerce numeric types, drop rows missing the target
    n = len(df)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df[config.TARGET].notna()].copy()
    record("2. Coerce numeric types, drop rows missing target", "-", n, df)

    # 3. Missing feature values
    n = len(df)
    notes = []
    feature_cols = ["vehicle_class", "engine_size_l", "cylinders", "transmission", "fuel_type"]
    shares = df[feature_cols].isna().mean()
    for col in feature_cols:
        if shares[col] == 0:
            continue
        if shares[col] < MISSING_THRESHOLD:
            df = df[df[col].notna()].copy()
            notes.append(f"{col}: {shares[col]:.2%} missing -> drop rows")
        else:
            numeric = col in NUMERIC_COLS
            value = df[col].median() if numeric else df[col].mode().iloc[0]
            df[col] = df[col].fillna(value)
            notes.append(f"{col}: {shares[col]:.2%} missing -> impute {value}")
    record("3. Missing feature values", "D11", n, df,
           "; ".join(notes) or "no missing values")

    # 4. Fully duplicated rows
    n = len(df)
    df = df.drop_duplicates().copy()
    record("4. Remove fully duplicated rows", "D5", n, df)

    # 5. Hybrid vehicles (model name contains "hybrid" or "HEV")
    n = len(df)
    df = features.flag_hybrid(df)
    removed = df.loc[df["is_hybrid"] == 1, ["model_year", "make", "model"]]
    examples = list((removed["make"] + " " + removed["model"]).drop_duplicates().head(10))
    _say("Examples of dropped hybrid vehicles:", "; ".join(examples))
    df = df[df["is_hybrid"] == 0].drop(columns="is_hybrid")
    record("5. Drop hybrid vehicles", "D3", n, df, "examples: " + "; ".join(examples))

    # 6. Rare fuel types E / N; shares are computed after step 5
    n = len(df)
    shares = {f: float((df["fuel_type"] == f).mean()) for f in RARE_FUELS}
    counts = {f: int((df["fuel_type"] == f).sum()) for f in RARE_FUELS}
    notes = []
    for fuel in RARE_FUELS:
        drop = shares[fuel] < RARE_FUEL_THRESHOLD
        notes.append(f"{fuel}: {counts[fuel]} rows = {shares[fuel]:.2%} -> "
                     f"{'drop' if drop else 'keep'}")
    df = df[~df["fuel_type"].isin([f for f in RARE_FUELS if shares[f] < RARE_FUEL_THRESHOLD])].copy()
    record("6. Filter fuel types E / N", "D4", n, df, "; ".join(notes))

    # 7. Transmission and vehicle groups
    n = len(df)
    df = features.parse_transmission(df)
    bad = df.loc[df["trans_type"].isna(), "transmission"]
    note = "all transmission codes valid" if bad.empty else f"dropped invalid codes: {sorted(bad.unique())}"
    df = df[df["trans_type"].notna()].copy()
    df["gears"] = df["gears"].astype(int)
    df = features.group_vehicle_class(df)
    df["cylinders"] = df["cylinders"].astype(int)
    df["model_year"] = df["model_year"].astype(int)
    record("7. Parse transmission, group vehicle class", "D9, D10", n, df, note)

    # 8. Target-leakage columns
    n = len(df)
    df = df.drop(columns=[c for c in config.LEAKAGE_COLS if c in df.columns])
    df = df.reset_index(drop=True)
    n_same = int(df.duplicated().sum())
    record("8. Drop leakage columns", "-", n, df,
           f"dropped {len(config.LEAKAGE_COLS)} columns; {n_same} rows identical on the remaining columns")

    log = pd.DataFrame(log)
    _say(log[["step", "decision", "rows_before", "rows_after", "rows_removed"]].to_string(index=False))

    # 9. Save
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_FILE, index=False, encoding="utf-8")
        log.to_csv(config.CLEANING_LOG_FILE, index=False, encoding="utf-8-sig")

    return (df, log) if return_log else df


def split(df: pd.DataFrame):
    """The ONE train/test split shared by the whole team.

    Returns X_train, X_test, y_train, y_test. Not one-hot encoded yet (done inside each model pipeline).
    """
    drop = config.ID_COLS + ["transmission", "vehicle_class", config.TARGET]
    X = df.drop(columns=drop)
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def get_feature_lists() -> tuple:
    """Returns (numeric_features, categorical_features, binary_features)."""
    numeric_features = ["engine_size_l", "cylinders", "gears", "model_year"]
    categorical_features = ["fuel_type", "trans_type", "vehicle_group"]
    binary_features = ["is_cvt"]
    return numeric_features, categorical_features, binary_features


def evaluate(y_true, y_pred, model_name: str) -> dict:
    """Compute MAE, MSE, RMSE and R² in the same unit, L/100 km.
    A model that predicts log(target) must convert back to L/100 km (np.exp) BEFORE calling this function.
    """
    mse = mean_squared_error(y_true, y_pred)
    return {
        "model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }
