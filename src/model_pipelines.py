"""Reusable BASE preprocessing and the M2 linear regression pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_NUMERIC = ["engine_size_l", "cylinders", "gears", "model_year"]
BASE_CATEGORICAL = ["fuel_type", "trans_type", "vehicle_group"]
BASE_REFERENCE = {"fuel_type": "X", "trans_type": "A", "vehicle_group": "small_car"}
BASE_FEATURES = BASE_NUMERIC + BASE_CATEGORICAL


def build_base_preprocessor(
    numeric=BASE_NUMERIC,
    categorical=BASE_CATEGORICAL,
    reference=BASE_REFERENCE,
) -> ColumnTransformer:
    """Select numeric features and one-hot encode against explicit references."""
    encoder = OneHotEncoder(
        drop=[reference[column] for column in categorical],
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("numeric", "passthrough", list(numeric)),
            ("categorical", encoder, list(categorical)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_m2_pipeline() -> Pipeline:
    """Predict combined fuel consumption from BASE in L/100 km."""
    return Pipeline([
        ("preprocess", build_base_preprocessor()),
        ("model", LinearRegression()),
    ])
