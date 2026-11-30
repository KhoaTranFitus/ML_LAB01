"""Các hàm tạo / biến đổi feature.

Người phụ trách: [Tên]
"""
import numpy as np
import pandas as pd

TRANS_TYPES = ["A", "AM", "AS", "AV", "M"]
TRANS_PATTERN = r"^([A-Z]+?)(\d*)$"

# vehicle_group -> các vehicle_class gốc (viết thường; "sport utility vehicle" đã đổi thành "suv")
VEHICLE_GROUPS = {
    "small_car": ["two-seater", "minicompact", "subcompact", "compact"],
    "large_car": ["mid-size", "full-size"],
    "wagon": ["station wagon: small", "station wagon: mid-size"],
    "suv_small": ["suv: small"],
    "suv_standard": ["suv: standard"],
    "pickup": ["pickup truck: small", "pickup truck: standard"],
    "van": ["minivan", "van: passenger", "special purpose vehicle"],
}
CLASS_TO_GROUP = {cls: group for group, classes in VEHICLE_GROUPS.items() for cls in classes}

# Luật dự phòng (D10), xét theo thứ tự: (các từ khóa phải có đủ một trong các bộ, nhóm)
KEYWORD_RULES = [
    ([("suv", "small")], "suv_small"),
    ([("suv",)], "suv_standard"),
    ([("pickup",)], "pickup"),
    ([("wagon",)], "wagon"),
    ([("van",), ("special",)], "van"),
    ([("two-seater",), ("compact",)], "small_car"),
    ([("mid",), ("full",)], "large_car"),
]

HYBRID_PATTERN = r"\bhybrid\b|\bhev\b"


def parse_transmission(df: pd.DataFrame, col: str = "transmission") -> pd.DataFrame:
    """Tách mã hộp số (vd: 'AS8', 'M6', 'AV') thành 3 cột:
    - trans_type : A, AM, AS, AV, M
    - gears      : số cấp số; AV không có số đi kèm -> 0 (D9)
    - is_cvt     : 1 nếu AV, ngược lại 0 (D9)

    Mã không hợp lệ (không khớp regex, loại lạ, hoặc thiếu số cấp mà không phải AV)
    -> trans_type và gears là NA; preprocess() sẽ bỏ dòng đó và ghi vào log.
    """
    out = df.copy()
    parts = out[col].astype("string").str.strip().str.extract(TRANS_PATTERN)
    trans_type = parts[0]
    gears = pd.to_numeric(parts[1], errors="coerce").astype("float64")
    is_av = (trans_type == "AV").fillna(False).to_numpy(dtype=bool)
    gears = gears.mask(is_av & gears.isna().to_numpy(), 0)

    valid = trans_type.isin(TRANS_TYPES).to_numpy(dtype=bool) & gears.notna().to_numpy()
    out["trans_type"] = trans_type.where(valid).astype(object)
    out["gears"] = gears.where(valid).astype("Int64")
    out["is_cvt"] = np.where(is_av & valid, 1, 0)
    return out


def _class_to_group(name: str) -> str:
    key = " ".join(str(name).split()).lower().replace("sport utility vehicle", "suv")
    if key in CLASS_TO_GROUP:
        return CLASS_TO_GROUP[key]
    for alternatives, group in KEYWORD_RULES:
        if any(all(word in key for word in words) for words in alternatives):
            return group
    raise ValueError(f"Không ánh xạ được phân khúc xe: {name!r}")


def group_vehicle_class(df: pd.DataFrame, col: str = "vehicle_class") -> pd.DataFrame:
    """Gom các phân khúc chi tiết thành 7 nhóm lớn, thêm cột `vehicle_group`."""
    out = df.copy()
    mapping = {name: _class_to_group(name) for name in out[col].unique()}
    out["vehicle_group"] = out[col].map(mapping)
    return out


def flag_hybrid(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    """Thêm cột tạm `is_hybrid` = 1 nếu tên mẫu xe có từ 'hybrid' hoặc 'HEV' (D3)."""
    out = df.copy()
    out["is_hybrid"] = (
        out[col].str.contains(HYBRID_PATTERN, case=False, regex=True, na=False).astype(int)
    )
    return out


def add_model_specific_features(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Feature riêng cho từng model (vd: engine_size² cho M5, tương tác cho M5).

    TODO: mỗi người bổ sung nhánh cho model của mình.
    """
    return df
