import joblib
import numpy as np
import pandas as pd
import pytest

from src.common import get_feature_lists, load_raw, preprocess, split
from src.model_pipelines import (
    BASE_CATEGORICAL,
    BASE_FEATURES,
    BASE_NUMERIC,
    BASE_REFERENCE,
    build_base_preprocessor,
    make_m2_pipeline,
    make_m5_pipeline,
)
from src.train import build_models, make_m2, make_m3, make_m4, make_m5

M5_INTERACTION_LEVELS = ["large_car", "pickup", "suv_small", "suv_standard", "van", "wagon"]


@pytest.fixture(scope="module")
def data_split():
    return split(preprocess(load_raw(), save=False))


@pytest.fixture(scope="module")
def fitted_m2(data_split):
    X_train, _, y_train, _ = data_split
    return make_m2_pipeline().fit(X_train, y_train)


@pytest.fixture(scope="module")
def fitted_m5(data_split):
    X_train, _, y_train, _ = data_split
    return make_m5_pipeline().fit(X_train, y_train)


def test_base_constants_match_common():
    numeric, categorical, binary = get_feature_lists()
    assert BASE_NUMERIC == numeric
    assert BASE_CATEGORICAL == categorical
    assert BASE_FEATURES == numeric + categorical
    assert not set(BASE_FEATURES) & set(binary)
    assert BASE_REFERENCE == {
        "fuel_type": "X", "trans_type": "A", "vehicle_group": "small_car"
    }


def test_m2_encoding_uses_all_nonreference_levels(fitted_m2, data_split):
    X_train = data_split[0]
    preprocessor = fitted_m2.named_steps["preprocess"]
    names = preprocessor.get_feature_names_out()
    assert preprocessor.transform(X_train).shape == (len(X_train), 17)
    assert len(names) == 17
    expected = set(BASE_NUMERIC)
    for column in BASE_CATEGORICAL:
        reference = BASE_REFERENCE[column]
        assert f"{column}_{reference}" not in names
        expected.update(f"{column}_{level}" for level in X_train[column].unique()
                        if level != reference)
    assert set(names) == expected
    assert "is_cvt" not in names


def test_base_preprocessor_accepts_numeric_subset(data_split):
    X_train = data_split[0]
    numeric = [column for column in BASE_NUMERIC if column != "cylinders"]
    preprocessor = build_base_preprocessor(numeric=numeric)
    assert preprocessor.fit_transform(X_train).shape == (len(X_train), 16)
    assert "cylinders" not in preprocessor.get_feature_names_out()


def test_m2_predicts_from_split_dataframe(fitted_m2, data_split):
    X_test = data_split[1]
    assert "is_cvt" in X_test
    predictions = fitted_m2.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()
    np.testing.assert_array_equal(
        predictions, fitted_m2.predict(X_test.assign(is_cvt=999, extra="ignored"))
    )


@pytest.mark.parametrize("column", BASE_CATEGORICAL)
def test_unknown_category_encodes_like_reference(fitted_m2, data_split, column):
    row = data_split[1].iloc[[0]]
    reference = row.assign(**{column: BASE_REFERENCE[column]})
    unknown = row.assign(**{column: "test_only_level"})
    preprocessor = fitted_m2.named_steps["preprocess"]
    with pytest.warns(UserWarning, match="unknown categories"):
        encoded_unknown = preprocessor.transform(unknown)
    np.testing.assert_array_equal(encoded_unknown, preprocessor.transform(reference))
    with pytest.warns(UserWarning, match="unknown categories"):
        predictions = fitted_m2.predict(unknown)
    np.testing.assert_array_equal(predictions, fitted_m2.predict(reference))


def test_encoder_learns_only_training_categories(fitted_m2, data_split):
    X_train, X_test, _, _ = data_split
    test_only = X_test.iloc[[0]].assign(fuel_type="test_only_level")
    encoder = fitted_m2.named_steps["preprocess"].named_transformers_["categorical"]
    with pytest.warns(UserWarning, match="unknown categories"):
        fitted_m2.predict(test_only)
    for column, categories in zip(BASE_CATEGORICAL, encoder.categories_):
        assert set(categories) == set(X_train[column].unique())
    assert "test_only_level" not in encoder.categories_[0]


def test_m2_joblib_round_trip(fitted_m2, data_split, tmp_path):
    X_test = data_split[1]
    path = tmp_path / "m2.joblib"
    joblib.dump(fitted_m2, path)
    restored = joblib.load(path)
    np.testing.assert_array_equal(restored.predict(X_test), fitted_m2.predict(X_test))


def test_build_models_registers_m2_in_order():
    models = build_models()
    names = list(models)
    assert "M2" in names
    assert names.index("M2") == names.index("M1") + 1


def test_make_m2_matches_base_pipeline(fitted_m2, data_split):
    X_train, X_test, y_train, _ = data_split
    features, pipeline = make_m2()
    assert features == BASE_FEATURES
    pipeline.fit(X_train[features], y_train)
    np.testing.assert_array_equal(
        pipeline.predict(X_test[features]), fitted_m2.predict(X_test)
    )


def test_m5_encoding_is_m2_plus_interactions(fitted_m2, fitted_m5, data_split):
    X_train = data_split[0]
    preprocessor = fitted_m5.named_steps["preprocess"]
    names = list(preprocessor.get_feature_names_out())
    m2_names = list(fitted_m2.named_steps["preprocess"].get_feature_names_out())
    interactions = [f"engine_size_l:vehicle_group_{level}" for level in M5_INTERACTION_LEVELS]
    assert names == m2_names + interactions
    assert preprocessor.transform(X_train).shape == (len(X_train), 23)
    assert "engine_size_l:vehicle_group_small_car" not in names
    assert "is_cvt" not in names


def test_m5_interaction_values(fitted_m5, data_split):
    X_train = data_split[0]
    preprocessor = fitted_m5.named_steps["preprocess"]
    encoded = pd.DataFrame(
        preprocessor.transform(X_train),
        columns=preprocessor.get_feature_names_out(), index=X_train.index,
    )
    for level in M5_INTERACTION_LEVELS:
        expected = X_train["engine_size_l"].where(X_train["vehicle_group"] == level, 0.0)
        np.testing.assert_array_equal(
            encoded[f"engine_size_l:vehicle_group_{level}"], expected.to_numpy(dtype=float)
        )
    small_car = X_train["vehicle_group"] == "small_car"
    interaction_cols = [f"engine_size_l:vehicle_group_{level}" for level in M5_INTERACTION_LEVELS]
    assert (encoded.loc[small_car, interaction_cols] == 0).all().all()


def test_m5_design_matrix_full_rank(fitted_m5, data_split):
    X_train = data_split[0]
    encoded = fitted_m5.named_steps["preprocess"].transform(X_train)
    design = np.column_stack([np.ones(len(encoded)), encoded])
    assert np.linalg.matrix_rank(design) == 24


def test_m5_unknown_group_encodes_like_reference(fitted_m5, data_split):
    row = data_split[1].iloc[[0]]
    reference = row.assign(vehicle_group="small_car")
    unknown = row.assign(vehicle_group="test_only_level")
    preprocessor = fitted_m5.named_steps["preprocess"]
    with pytest.warns(UserWarning, match="unknown categories"):
        encoded_unknown = preprocessor.transform(unknown)
    np.testing.assert_array_equal(encoded_unknown, preprocessor.transform(reference))


def test_m5_joblib_round_trip(fitted_m5, data_split, tmp_path):
    X_test = data_split[1]
    path = tmp_path / "m5.joblib"
    joblib.dump(fitted_m5, path)
    restored = joblib.load(path)
    predictions = restored.predict(X_test)
    assert np.isfinite(predictions).all()
    np.testing.assert_array_equal(predictions, fitted_m5.predict(X_test))


def test_make_m5_registered(fitted_m5, data_split):
    X_train, X_test, y_train, _ = data_split
    assert "M5" in build_models()
    features, pipeline = make_m5()
    assert features == BASE_FEATURES
    pipeline.fit(X_train[features], y_train)
    np.testing.assert_array_equal(
        pipeline.predict(X_test[features]), fitted_m5.predict(X_test)
    )


def _legacy_m3_pipeline():
    """M3 as originally written (own encoder), kept as the reference for the refactor."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(drop=["X", "A", "small_car"], handle_unknown="ignore",
                               sparse_output=False), BASE_CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", pre), ("lr", LinearRegression())])


def test_m3_encoding_is_m2_minus_cylinders(fitted_m2, data_split):
    X_train, _, y_train, _ = data_split
    features, m3 = make_m3()
    m3.fit(X_train[features], y_train)
    m3_names = list(m3[:-1].get_feature_names_out())
    m2_names = [n for n in fitted_m2[:-1].get_feature_names_out() if n != "cylinders"]
    assert "cylinders" not in m3_names
    assert sorted(m3_names) == sorted(m2_names)
    assert len(m3_names) + 1 == 17


def test_m3_matches_legacy_predictions(data_split):
    X_train, X_test, y_train, _ = data_split
    features, m3 = make_m3()
    m3.fit(X_train[features], y_train)
    legacy = _legacy_m3_pipeline().fit(X_train[features], y_train)
    np.testing.assert_allclose(m3.predict(X_test[features]), legacy.predict(X_test[features]),
                               rtol=0, atol=1e-9)


def test_m3_test_rmse_unchanged(data_split):
    X_train, X_test, y_train, y_test = data_split
    features, m3 = make_m3()
    m3.fit(X_train[features], y_train)
    rmse = float(np.sqrt(np.mean((y_test - m3.predict(X_test[features])) ** 2)))
    assert rmse == pytest.approx(1.3394317, abs=1e-6)  # value recorded before the refactor


@pytest.fixture(scope="module")
def fitted_m4(data_split):
    X_train, _, y_train, _ = data_split
    features, m4 = make_m4()
    return features, m4.fit(X_train[features], y_train)


def test_m4_predicts_l_per_100_km(fitted_m4, data_split):
    features, m4 = fitted_m4
    _, X_test, _, y_test = data_split
    pred = m4.predict(X_test[features])
    assert pred.shape == (len(X_test),)
    assert (pred > 0).all()
    assert abs(pred.mean() - y_test.mean()) < 1.0  # L/100 km scale, not log scale


def test_m4_matches_notebook_06_test_rmse(fitted_m4, data_split):
    features, m4 = fitted_m4
    _, X_test, _, y_test = data_split
    rmse = float(np.sqrt(np.mean((y_test - m4.predict(X_test[features])) ** 2)))
    assert rmse == pytest.approx(1.3135, abs=5e-5)


def test_m4_is_m2_features_with_log_target(fitted_m4, data_split):
    features, m4 = fitted_m4
    X_train, _, y_train, _ = data_split
    assert features == list(BASE_FEATURES)
    inner = m4.regressor_
    assert inner[:-1].get_feature_names_out().shape[0] + 1 == 18
    # the inner model is fitted on log(y): its raw output exponentiates to m4.predict
    raw = inner.predict(X_train[features].head(5))
    np.testing.assert_allclose(np.exp(raw), m4.predict(X_train[features].head(5)))


def test_m4_joblib_round_trip(fitted_m4, data_split, tmp_path):
    features, m4 = fitted_m4
    _, X_test, _, _ = data_split
    path = tmp_path / "m4.pkl"
    joblib.dump(m4, path)
    np.testing.assert_allclose(joblib.load(path).predict(X_test[features]), m4.predict(X_test[features]))


def test_build_models_registers_all_five():
    assert list(build_models()) == ["M1", "M2", "M3", "M4", "M5"]
