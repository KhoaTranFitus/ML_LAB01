import joblib
import numpy as np
import pytest

from src.common import get_feature_lists, load_raw, preprocess, split
from src.model_pipelines import (
    BASE_CATEGORICAL,
    BASE_FEATURES,
    BASE_NUMERIC,
    BASE_REFERENCE,
    build_base_preprocessor,
    make_m2_pipeline,
)
from src.train import build_models, make_m2


@pytest.fixture(scope="module")
def data_split():
    return split(preprocess(load_raw(), save=False))


@pytest.fixture(scope="module")
def fitted_m2(data_split):
    X_train, _, y_train, _ = data_split
    return make_m2_pipeline().fit(X_train, y_train)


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
