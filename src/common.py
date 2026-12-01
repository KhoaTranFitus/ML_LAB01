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

from src import config, features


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
MISSING_THRESHOLD = 0.01    # D11
RARE_FUELS = ["E", "N"]     # D4
RARE_FUEL_THRESHOLD = 0.01  # D4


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


def preprocess(df: pd.DataFrame, save: bool = True, return_log: bool = False):
    """Làm sạch dữ liệu dùng chung (nhận kết quả của load_raw()).

    Trả về DataFrame đã làm sạch; nếu return_log=True trả về (df, log).
    save=True: ghi config.PROCESSED_FILE và config.CLEANING_LOG_FILE.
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

    # 1. Dòng trống, dòng chú thích còn sót (không có năm / hãng / mẫu xe)
    n = len(df)
    year = pd.to_numeric(df["model_year"], errors="coerce")
    df = df[year.notna() & df["make"].notna() & df["model"].notna()].copy()
    record("1. Bỏ dòng trống / chú thích", "-", n, df)

    # 2. Ép kiểu số, bỏ dòng thiếu target
    n = len(df)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df[config.TARGET].notna()].copy()
    record("2. Ép kiểu số, bỏ dòng thiếu target", "-", n, df)

    # 3. Giá trị thiếu ở feature (D11)
    n = len(df)
    notes = []
    feature_cols = ["vehicle_class", "engine_size_l", "cylinders", "transmission", "fuel_type"]
    shares = df[feature_cols].isna().mean()
    for col in feature_cols:
        if shares[col] == 0:
            continue
        if shares[col] < MISSING_THRESHOLD:
            df = df[df[col].notna()].copy()
            notes.append(f"{col}: thiếu {shares[col]:.2%} -> bỏ dòng")
        else:
            numeric = col in NUMERIC_COLS
            value = df[col].median() if numeric else df[col].mode().iloc[0]
            df[col] = df[col].fillna(value)
            notes.append(f"{col}: thiếu {shares[col]:.2%} -> điền {value}")
    record("3. Giá trị thiếu ở feature", "D11", n, df,
           "; ".join(notes) or "không có giá trị thiếu")

    # 4. Dòng trùng hoàn toàn (D5)
    n = len(df)
    df = df.drop_duplicates().copy()
    record("4. Xóa dòng trùng hoàn toàn", "D5", n, df)

    # 5. Xe hybrid (D3)
    n = len(df)
    df = features.flag_hybrid(df)
    removed = df.loc[df["is_hybrid"] == 1, ["model_year", "make", "model"]]
    examples = list((removed["make"] + " " + removed["model"]).drop_duplicates().head(10))
    _say("Ví dụ xe hybrid bị bỏ:", "; ".join(examples))
    df = df[df["is_hybrid"] == 0].drop(columns="is_hybrid")
    record("5. Bỏ xe hybrid", "D3", n, df, "ví dụ: " + "; ".join(examples))

    # 6. Nhiên liệu hiếm E / N (D4), tỉ lệ tính sau bước 5
    n = len(df)
    shares = {f: float((df["fuel_type"] == f).mean()) for f in RARE_FUELS}
    counts = {f: int((df["fuel_type"] == f).sum()) for f in RARE_FUELS}
    notes = []
    for fuel in RARE_FUELS:
        drop = shares[fuel] < RARE_FUEL_THRESHOLD
        notes.append(f"{fuel}: {counts[fuel]} dòng = {shares[fuel]:.2%} -> "
                     f"{'bỏ' if drop else 'giữ'}")
    df = df[~df["fuel_type"].isin([f for f in RARE_FUELS if shares[f] < RARE_FUEL_THRESHOLD])].copy()
    record("6. Lọc nhiên liệu E / N", "D4", n, df, "; ".join(notes))

    # 7. Hộp số và nhóm phân khúc (D9, D10)
    n = len(df)
    df = features.parse_transmission(df)
    bad = df.loc[df["trans_type"].isna(), "transmission"]
    note = "mọi mã hộp số hợp lệ" if bad.empty else f"bỏ mã không hợp lệ: {sorted(bad.unique())}"
    df = df[df["trans_type"].notna()].copy()
    df["gears"] = df["gears"].astype(int)
    df = features.group_vehicle_class(df)
    df["cylinders"] = df["cylinders"].astype(int)
    df["model_year"] = df["model_year"].astype(int)
    record("7. Tách hộp số, gom phân khúc", "D9, D10", n, df, note)

    # 8. Cột rò rỉ target
    n = len(df)
    df = df.drop(columns=[c for c in config.LEAKAGE_COLS if c in df.columns])
    df = df.reset_index(drop=True)
    n_same = int(df.duplicated().sum())
    record("8. Bỏ cột rò rỉ", "-", n, df,
           f"bỏ {len(config.LEAKAGE_COLS)} cột; {n_same} dòng giống nhau trên các cột còn lại")

    log = pd.DataFrame(log)
    _say(log[["step", "decision", "rows_before", "rows_after", "rows_removed"]].to_string(index=False))

    # 9. Lưu
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_FILE, index=False, encoding="utf-8")
        log.to_csv(config.CLEANING_LOG_FILE, index=False, encoding="utf-8-sig")

    return (df, log) if return_log else df


def split(df: pd.DataFrame):
    """Chia train/test DUY NHẤT một cách cho cả nhóm.

    Trả về X_train, X_test, y_train, y_test. Chưa one-hot (làm trong pipeline từng model).
    """
    drop = config.ID_COLS + ["transmission", "vehicle_class", config.TARGET]
    X = df.drop(columns=drop)
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def get_feature_lists() -> tuple:
    """Trả về (numeric_features, categorical_features, binary_features)."""
    numeric_features = ["engine_size_l", "cylinders", "gears", "model_year"]
    categorical_features = ["fuel_type", "trans_type", "vehicle_group"]
    binary_features = ["is_cvt"]
    return numeric_features, categorical_features, binary_features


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
