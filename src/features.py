"""Feature construction and transformation helpers.

Owner: [Name]
"""
import numpy as np
import pandas as pd

TRANS_TYPES = ["A", "AM", "AS", "AV", "M"]
TRANS_PATTERN = r"^([A-Z]+?)(\d*)$"

# vehicle_group -> original vehicle_class values (lower-case; "sport utility vehicle" is renamed to "suv")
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

# Fallback rules (D10), checked in order: (keyword sets - all keywords of at least one set must be present, group)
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
    """Split a transmission code (e.g. 'AS8', 'M6', 'AV') into 3 columns:
    - trans_type : A, AM, AS, AV, M
    - gears      : number of gears; AV without a number -> 0 (D9)
    - is_cvt     : 1 if AV, otherwise 0 (D9)

    Invalid codes (regex mismatch, unknown type, or missing gear count for a non-AV type)
    -> trans_type and gears are NA; preprocess() drops the row and records it in the log.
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
    raise ValueError(f"Cannot map vehicle class: {name!r}")


def group_vehicle_class(df: pd.DataFrame, col: str = "vehicle_class") -> pd.DataFrame:
    """Group detailed vehicle classes into 7 groups and add the `vehicle_group` column."""
    out = df.copy()
    mapping = {name: _class_to_group(name) for name in out[col].unique()}
    out["vehicle_group"] = out[col].map(mapping)
    return out


def flag_hybrid(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    """Add a temporary `is_hybrid` column = 1 if the model name contains 'hybrid' or 'HEV' (D3)."""
    out = df.copy()
    out["is_hybrid"] = (
        out[col].str.contains(HYBRID_PATTERN, case=False, regex=True, na=False).astype(int)
    )
    return out


def add_model_specific_features(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Model-specific features (e.g. interaction terms for M5).

    TODO: each owner adds a branch for their own model.
    """
    return df
