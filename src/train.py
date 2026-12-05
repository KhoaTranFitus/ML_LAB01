"""Train all models, then save the comparison table and the best model.

Run:  python -m src.train
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.common import load_raw, preprocess, split, evaluate
from src.model_pipelines import BASE_FEATURES, make_m2_pipeline, make_m5_pipeline


NUMERIC_M3 = ["engine_size_l", "gears", "model_year"]  # BASE without cylinders
CATEGORICAL = ["fuel_type", "trans_type", "vehicle_group"]
REFERENCE = ["X", "A", "small_car"]  # reference levels, in the same order as CATEGORICAL


def make_m1():
    """M1 (Trần Đình Khoa): comb_l100 ~ engine_size_l (2 columns including the intercept)."""
    features = ["engine_size_l"]
    pre = ColumnTransformer([("num", "passthrough", features)], verbose_feature_names_out=False)
    return features, Pipeline([("prep", pre), ("lr", LinearRegression())])


def make_m2():
    """M2 (Nguyễn Trung Hiếu): comb_l100 ~ BASE (18 columns including the intercept)."""
    return list(BASE_FEATURES), make_m2_pipeline()


def make_m3():
    """M3 (Trịnh Tấn Phát): comb_l100 ~ BASE without cylinders (17 columns including the intercept)."""
    features = NUMERIC_M3 + CATEGORICAL
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(drop=REFERENCE, handle_unknown="ignore", sparse_output=False),
          CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return features, Pipeline([("prep", pre), ("lr", LinearRegression())])


def make_m5():
    """M5 (Lại Minh Thông): comb_l100 ~ BASE + engine_size_l × vehicle_group (24 columns including the intercept)."""
    return list(BASE_FEATURES), make_m5_pipeline()


def build_models() -> dict:
    """Return a dict {model name: (feature list, sklearn pipeline)}.

    TODO: each owner adds their own model (design: docs/model_design.md).
      BASE = engine_size_l, cylinders, gears, model_year
             + one-hot fuel_type, trans_type, vehicle_group
      M1 – Trần Đình Khoa:    comb_l100 ~ engine_size_l (baseline)
      M2 – Nguyễn Trung Hiếu: comb_l100 ~ BASE
      M3 – Trịnh Tấn Phát:    comb_l100 ~ BASE without cylinders (multicollinearity check)
      M4 – Lê Minh Đức:       log(comb_l100) ~ BASE (np.exp before evaluate)
      M5 – Lại Minh Thông:    comb_l100 ~ BASE + engine_size_l × vehicle_group
    """
    return {"M1": make_m1(), "M2": make_m2(), "M3": make_m3(), "M5": make_m5()}


def main():
    df = preprocess(load_raw())
    X_train, X_test, y_train, y_test = split(df)

    rows = []
    for name, model in build_models().items():
        # TODO: fit, predict, convert back to L/100 km for log models, then evaluate
        pass

    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "comparison.csv", index=False)
    # TODO: save the best model: joblib.dump(model, config.MODELS_DIR / "best_model.pkl")


if __name__ == "__main__":
    main()