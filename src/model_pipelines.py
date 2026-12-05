"""Reusable BASE preprocessing and the M2 / M5 linear regression pipelines."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_NUMERIC = ["engine_size_l", "cylinders", "gears", "model_year"]
BASE_CATEGORICAL = ["fuel_type", "trans_type", "vehicle_group"]
BASE_REFERENCE = {"fuel_type": "X", "trans_type": "A", "vehicle_group": "small_car"}
BASE_FEATURES = BASE_NUMERIC + BASE_CATEGORICAL


def _base_transformers(numeric, categorical, reference) -> list:
    """Numeric passthrough + one-hot encoding against explicit reference levels."""
    encoder = OneHotEncoder(
        drop=[reference[column] for column in categorical],
        handle_unknown="ignore",
        sparse_output=False,
    )
    return [
        ("numeric", "passthrough", list(numeric)),
        ("categorical", encoder, list(categorical)),
    ]


def build_base_preprocessor(
    numeric=BASE_NUMERIC,
    categorical=BASE_CATEGORICAL,
    reference=BASE_REFERENCE,
) -> ColumnTransformer:
    """Select numeric features and one-hot encode against explicit references."""
    return ColumnTransformer(
        _base_transformers(numeric, categorical, reference),
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_m2_pipeline() -> Pipeline:
    """Predict combined fuel consumption from BASE in L/100 km."""
    return Pipeline([
        ("preprocess", build_base_preprocessor()),
        ("model", LinearRegression()),
    ])


class EngineGroupInteraction(BaseEstimator, TransformerMixin):
    """Interaction columns `numeric × group` for every non-reference group level.

    Input: a 2-column DataFrame (numeric column, categorical column).
    Output: one column per non-reference level seen in fit(), equal to the numeric value
    for rows of that level and 0 otherwise. The reference level and levels unseen in fit()
    give all zeros, matching the one-hot encoder's `handle_unknown="ignore"`.
    """

    def __init__(self, reference=BASE_REFERENCE["vehicle_group"]):
        self.reference = reference

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.numeric_, self.group_ = X.columns[0], X.columns[1]
        levels = sorted(pd.unique(X[self.group_].astype(str)))
        self.levels_ = [level for level in levels if level != self.reference]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        numeric = X[self.numeric_].to_numpy(dtype=float)
        group = X[self.group_].astype(str).to_numpy()
        return np.column_stack([numeric * (group == level) for level in self.levels_])

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [f"{self.numeric_}:{self.group_}_{level}" for level in self.levels_], dtype=object
        )


def build_m5_preprocessor() -> ColumnTransformer:
    """BASE encoding plus `engine_size_l × vehicle_group` interactions (reference small_car)."""
    return ColumnTransformer(
        _base_transformers(BASE_NUMERIC, BASE_CATEGORICAL, BASE_REFERENCE)
        + [("interaction", EngineGroupInteraction(), ["engine_size_l", "vehicle_group"])],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_m5_pipeline() -> Pipeline:
    """Predict combined fuel consumption from BASE + engine_size_l × vehicle_group in L/100 km."""
    return Pipeline([
        ("preprocess", build_m5_preprocessor()),
        ("model", LinearRegression()),
    ])
