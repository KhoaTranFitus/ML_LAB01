"""Train all models, then save the comparison table and the best model.

Run:  python -m src.train
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import Pipeline

from src import config
from src.common import load_raw, preprocess, split, evaluate
from src.model_pipelines import (
    BASE_FEATURES, build_base_preprocessor, make_m2_pipeline, make_m5_pipeline,
)


NUMERIC_M3 = ["engine_size_l", "gears", "model_year"]  # BASE without cylinders
CATEGORICAL = ["fuel_type", "trans_type", "vehicle_group"]
REFERENCE = ["X", "A", "small_car"]  # reference levels, in the same order as CATEGORICAL
SELECTED_MODEL = "M5"  # Team selection from 08_comparison_interpretation.ipynb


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
    pipeline = Pipeline([
        ("preprocess", build_base_preprocessor(numeric=NUMERIC_M3)),
        ("model", LinearRegression()),
    ])
    return features, pipeline


def make_m4():
    """M4 (Lê Minh Đức): log(comb_l100) ~ BASE (18 columns including the intercept).

    The M2 pipeline is wrapped in a TransformedTargetRegressor, so it is fitted on
    log(comb_l100) while predict() already returns L/100 km (no manual np.exp needed).
    """
    model = TransformedTargetRegressor(
        regressor=make_m2_pipeline(), func=np.log, inverse_func=np.exp
    )
    return list(BASE_FEATURES), model


def make_m5():
    """M5 (Lại Minh Thông): comb_l100 ~ BASE + engine_size_l × vehicle_group (24 columns including the intercept)."""
    return list(BASE_FEATURES), make_m5_pipeline()


def build_models() -> dict:
    """Return a dict {model name: (feature list, estimator)}.

    Every estimator takes a DataFrame of the original features and returns L/100 km
    from predict() (M4 wraps its log-target pipeline in a TransformedTargetRegressor).
    Design: report.pdf, section 3.
      BASE = engine_size_l, cylinders, gears, model_year
             + one-hot fuel_type, trans_type, vehicle_group
      M1 - Trần Đình Khoa:    comb_l100 ~ engine_size_l (baseline)
      M2 - Nguyễn Trung Hiếu: comb_l100 ~ BASE
      M3 - Trịnh Tấn Phát:    comb_l100 ~ BASE without cylinders
      M4 - Lê Minh Đức:       log(comb_l100) ~ BASE
      M5 - Lại Minh Thông:    comb_l100 ~ BASE + engine_size_l x vehicle_group
    """
    return {
        "M1": make_m1(),
        "M2": make_m2(),
        "M3": make_m3(),
        "M4": make_m4(),
        "M5": make_m5(),
    }


def main():
    df = preprocess(load_raw())
    X_train, X_test, y_train, y_test = split(df)
    groups = (df.loc[X_train.index, "make"] + "|" + df.loc[X_train.index, "model"]).to_numpy()

    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    gkf = GroupKFold(n_splits=config.CV_FOLDS)

    rows = []
    fitted_models = {}

    for name, (features, estimator) in build_models().items():
        fitted = clone(estimator).fit(X_train[features], y_train)
        fitted_models[name] = fitted

        y_pred = fitted.predict(X_test[features])
        metrics = evaluate(y_test, y_pred, name)

        cv_scores = -cross_val_score(
            clone(estimator),
            X_train[features],
            y_train,
            cv=kf,
            scoring="neg_root_mean_squared_error",
        )
        gkf_scores = -cross_val_score(
            clone(estimator),
            X_train[features],
            y_train,
            cv=gkf,
            groups=groups,
            scoring="neg_root_mean_squared_error",
        )

        inner = getattr(fitted, "regressor_", fitted)
        n_columns = inner[:-1].transform(X_train[features].iloc[:1]).shape[1] + 1

        metrics.update({
            "CV_RMSE_mean": float(cv_scores.mean()),
            "CV_RMSE_std": float(cv_scores.std(ddof=1)),
            "Group_RMSE_mean": float(gkf_scores.mean()),
            "Group_RMSE_std": float(gkf_scores.std(ddof=1)),
            "columns": int(n_columns),
            "selected": name == SELECTED_MODEL,
        })
        rows.append(metrics)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df = pd.DataFrame(rows)
    comparison_df.round(6).to_csv(config.RESULTS_DIR / "comparison.csv", index=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model = fitted_models[SELECTED_MODEL]
    joblib.dump(best_model, config.MODELS_DIR / "best_model.pkl")
    print(f"Saved {SELECTED_MODEL} to {config.MODELS_DIR / 'best_model.pkl'}")
    print(f"Saved comparison table to {config.RESULTS_DIR / 'comparison.csv'}")


if __name__ == "__main__":
    main()