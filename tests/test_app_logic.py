"""Catalogue selection, real pipeline prediction and chart data for the comparison app."""

import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from app import logic
from src import config
from src.model_pipelines import BASE_FEATURES


SILVERADO = ("Chevrolet", "Silverado 4WD", 2021)
KEY = ["engine_size_l", "cylinders", "transmission", "fuel_type", "vehicle_class"]


@pytest.fixture(scope="module")
def df():
    return logic.load_data()


def test_model_info_matches_comparison_csv():
    comparison = pd.read_csv(config.RESULTS_DIR / "comparison.csv")
    expected, = comparison.loc[comparison["selected"].isin([True, "True"])].to_dict("records")
    info = logic.model_info(logic.load_metrics())

    assert info.code == expected["model"]
    assert info.name == logic.MODEL_NAMES[expected["model"]]
    assert info.mae == expected["MAE"]
    assert info.rmse == expected["RMSE"]
    assert info.r2 == expected["R2"]
    for field, column in [
        ("group_rmse_mean", "Group_RMSE_mean"), ("group_rmse_std", "Group_RMSE_std"),
    ]:
        value = expected.get(column)
        assert getattr(info, field) == (None if pd.isna(value) else value)


@pytest.mark.parametrize("group_values", [{}, {"Group_RMSE_mean": "", "Group_RMSE_std": " "}])
def test_model_info_without_group_metrics(tmp_path, group_values):
    path = tmp_path / "comparison.csv"
    pd.DataFrame([dict(model="M1", MAE=1, RMSE=2, R2=0.5, selected=True, **group_values)]).to_csv(
        path, index=False
    )

    info = logic.model_info(logic.load_metrics(path))

    assert info.group_rmse_mean is None
    assert info.group_rmse_std is None


def test_model_info_accepts_string_flags_and_unknown_code():
    metrics = pd.DataFrame([
        dict(model="M1", MAE=1, RMSE=2, R2=0.5, selected="False"),
        dict(model="M6", MAE=2, RMSE=3, R2=0.4, selected="True"),
    ])

    info = logic.model_info(metrics)

    assert info.code == info.name == "M6"
    assert (info.mae, info.rmse, info.r2) == (2, 3, 0.4)


@pytest.mark.parametrize(("selected", "count"), [([False, False], 0), ([True, True], 2)])
def test_model_info_requires_exactly_one_selected_model(selected, count):
    with pytest.raises(ValueError, match=f"Expected exactly one selected model.*found {count}"):
        logic.model_info(pd.DataFrame({"selected": selected}))


def independent_default(rows, year):
    years = defaultdict(set)
    for values in rows[KEY + ["model_year"]].itertuples(index=False, name=None):
        years[values[:-1]].add(values[-1])
    return min((key for key in years if year in years[key]), key=lambda key: (-len(years[key]), key))


@pytest.mark.parametrize(("a", "b", "sentence", "percent"), [
    (8, 10, "B uses 2.0 L/100 km more than A (+25%)", 25),
    (10, 8, "B uses 2.0 L/100 km less than A (-20%)", -20),
    (9, 9, "A and B use the same amount of fuel.", 0),
    (10, 10.04, "A and B use the same amount of fuel.", 0.4),
])
def test_comparison(a, b, sentence, percent):
    assert logic.comparison_sentence(a, b) == sentence
    assert logic.comparison_values(a, b) == pytest.approx((b - a, percent))


def test_dependent_filters(df):
    assert logic.makes(df) == sorted(set(df.make))
    for make in ["Chevrolet", "Acura"]:
        rows = df[df.make == make]
        assert logic.models_of(df, make) == sorted(set(rows.model))
        for model in rows.model.unique():
            assert logic.years_of(df, make, model) == sorted(set(rows.loc[rows.model == model, "model_year"]))


def test_multivariant_default(df):
    make, model, year = SILVERADO
    rows = df[(df.make == make) & (df.model == model)]
    expected = independent_default(rows, year)
    actual = logic.variants(df, *SILVERADO)
    assert len(actual) > 1
    assert actual == sorted(set(rows.loc[rows.model_year == year, KEY].itertuples(index=False, name=None)))
    assert logic.default_variant(df, *SILVERADO) == expected
    assert logic.default_variant(df, *SILVERADO) == expected
    assert logic.default_variant(rows.sample(frac=1, random_state=7), *SILVERADO) == expected


def test_single_variant_default(df):
    sizes = df.drop_duplicates(["make", "model", "model_year", *KEY]).groupby(["make", "model", "model_year"]).size()
    selection = sizes[sizes == 1].index[0]
    only, = logic.variants(df, *selection)
    assert logic.default_variant(df, *selection) == only


def test_default_counts_distinct_years_before_breaking_ties(df):
    make, model, year = SILVERADO
    row = df[(df.make == make) & (df.model == model)].iloc[[0]]
    repeated = row.assign(model_year=year, engine_size_l=2.7)
    history = row.assign(model_year=year, engine_size_l=5.3, cylinders=6)
    history = pd.concat([history, history.assign(model_year=year + 1)])
    catalogue = pd.concat([history.assign(engine_size_l=6.2), history.assign(cylinders=8),
                           history, repeated, repeated, repeated], ignore_index=True)
    winner = logic.default_variant(catalogue, *SILVERADO)
    assert (winner.engine_size_l, winner.cylinders) == (5.3, 6)


def test_customisation_and_variant_measurements(df):
    for variant in logic.variants(df, *SILVERADO):
        spec = logic.vehicle_spec(df, *SILVERADO, variant)
        rows = df[(df.make == spec.make) & (df.model == spec.model) & (df.model_year == spec.year)]
        row = rows.loc[rows[KEY].eq(list(variant)).all(axis=1)].iloc[0]
        assert spec.measured == row.comb_l100
        assert not spec.customised
        assert spec.label == f"Chevrolet Silverado 4WD ({variant.engine_size_l:.1f}L)"
        assert spec.effective.trans_type == row.trans_type
        assert spec.effective.gears == row.gears
        assert spec.effective.vehicle_group == row.vehicle_group
        changes = dict(engine_size_l=7.0, cylinders=16, trans_type="AV", gears=0,
                       fuel_type="E", vehicle_group="van")
        for field, value in changes.items():
            edited = spec.adjust(**{field: value})
            assert edited.label == "Custom vehicle (based on Chevrolet Silverado 4WD 2021)"
            assert edited.customised and edited.measured is None
            assert edited.adjust(**{field: getattr(spec.effective, field)}) == spec


def test_peer_ranking_against_catalogue(df):
    a = logic.vehicle_spec(df, *SILVERADO)
    b = logic.vehicle_spec(df, "Chevrolet", "Silverado", 2021)
    excluded = {(a.make, a.model), (b.make, b.model)}
    peers = logic.peer_vehicles(df, a, excluded)
    expected = []
    for (make, model), rows in df.groupby(["make", "model"]):
        if (make, model) in excluded:
            continue
        year = rows.model_year.max()
        key = independent_default(rows, year)
        latest = rows[rows.model_year == year]
        row = latest.loc[latest[KEY].eq(list(key)).all(axis=1)].iloc[0]
        if row.vehicle_group == a.effective.vehicle_group:
            distance = abs(round(row.engine_size_l * 10) - round(a.effective.engine_size_l * 10))
            expected.append((distance, make, model, year, key, row.comb_l100))
    assert len(peers) == 3
    assert [(p.make, p.model, p.year, p.variant, p.measured) for p in peers] == [
        item[1:] for item in sorted(expected)[:3]
    ]


def test_sparse_peers_use_effective_group_and_each_latest_year(df):
    pickup = df[(df.make == SILVERADO[0]) & (df.model == SILVERADO[1])].iloc[[0]]
    van = df[df.vehicle_group == "van"].iloc[[0]]
    tiny = pd.concat([
        pickup, van.assign(make="Test", model="One", model_year=2022),
        van.assign(make="Test", model="One", model_year=2023),
        van.assign(make="Test", model="Two", model_year=2021),
        pickup.assign(make="Test", model="Two", model_year=2024),
    ], ignore_index=True)
    spec = logic.vehicle_spec(tiny, *SILVERADO)
    excluded = {(spec.make, spec.model), ("Test", "Two")}
    assert logic.peer_vehicles(tiny, spec, excluded) == []
    peers = logic.peer_vehicles(tiny, spec.adjust(vehicle_group="van"), {(spec.make, spec.model)})
    assert [(p.model, p.year, p.effective.vehicle_group) for p in peers] == [("One", 2023, "van")]


def test_model_fresh_import():
    # Start with only the script directory on the project import path, as in Streamlit.
    code = """
import sys
sys.path.insert(0, sys.argv[1])
assert 'src.model_pipelines' not in sys.modules
import logic
model = logic.load_model()
spec = logic.vehicle_spec(logic.load_data(), 'Chevrolet', 'Silverado 4WD', 2021)
assert 3 < logic.predict(model, logic.build_features(spec)) < 30
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(logic.__file__).parent)], check=True)


def test_raw_prediction_and_identical_chart(df):
    model = logic.load_model()
    spec = logic.vehicle_spec(df, *SILVERADO)
    features = logic.build_features(spec)
    assert features.columns.tolist() == BASE_FEATURES
    pred = logic.predict(model, spec)
    assert isinstance(pred, float) and np.isfinite(pred) and 3 < pred < 30
    assert logic.predict(model, features) == pred
    np.testing.assert_allclose(logic.predict(model, pd.concat([features, features])), [pred, pred])
    assert "same" in logic.comparison_sentence(pred, pred)
    peers = logic.peer_vehicles(df, spec, {(spec.make, spec.model)})
    chart = logic.chart1_frame(spec, spec, pred, pred, peers, peers)
    assert chart.consumption.is_monotonic_increasing and chart.label.is_unique
    selected = chart[chart.role.isin(["A", "B"])]
    assert set(selected.role) == {"A", "B"}
    assert (selected.consumption == pred).all() and (selected.measured == spec.measured).all()
    assert set(chart.loc[chart.role == "Peer", "label"]) == {p.label for p in peers}
    edited = spec.adjust(engine_size_l=7.0)
    custom_chart = logic.chart1_frame(edited, spec, logic.predict(model, edited), pred)
    assert pd.isna(custom_chart.loc[custom_chart.role == "A", "measured"].item())


@pytest.fixture(scope="module")
def model():
    return logic.load_model()


def test_engine_size_curve(df, model):
    spec = logic.vehicle_spec(df, *SILVERADO).adjust(cylinders=8, fuel_type="E", engine_size_l=5.2)
    sizes = np.round(np.arange(1.0, 8.01, 0.1), 1)
    curve = logic.engine_size_curve(model, spec, sizes)

    assert list(curve.columns) == ["size", "pred"]
    assert len(curve) == 71
    np.testing.assert_array_equal(curve["size"], sizes)
    assert curve.loc[curve["size"] == spec.effective.engine_size_l, "pred"].item() == pytest.approx(
        logic.predict(model, spec)
    )
    pd.testing.assert_frame_equal(curve, logic.engine_size_curve(model, spec.adjust(), sizes))
    for size in (1.0, 8.0):
        assert curve.loc[curve["size"] == size, "pred"].item() == pytest.approx(
            logic.predict(model, spec.adjust(engine_size_l=size))
        )


@pytest.mark.parametrize("by", ["cylinders", "vehicle_group"])
def test_data_range(df, by):
    spec = logic.vehicle_spec(df, *SILVERADO).adjust(cylinders=4, vehicle_group="van")
    sizes = df.loc[df[by] == getattr(spec.effective, by), "engine_size_l"]
    assert logic.data_range(spec, df, by=by) == (sizes.min(), sizes.max())
    custom = spec.adjust(cylinders=99, vehicle_group="unseen")
    assert logic.data_range(custom, df, by=by) is None


def test_range_key_saved_model(model):
    assert logic.range_key(model) == "cylinders"


@pytest.mark.parametrize(("columns", "expected"), [
    (["engine_size_l"], "vehicle_group"),
    (["engine_size_l", "cylinders"], "cylinders"),
])
def test_range_key_fitted_pipeline(columns, expected):
    frame = pd.DataFrame({"engine_size_l": [1.0, 2.0, 3.0], "cylinders": [4, 4, 6]})[columns]
    prep = ColumnTransformer([("inputs", "passthrough", columns)])
    model = TransformedTargetRegressor(regressor=make_pipeline(prep, LinearRegression()))
    model.fit(frame, [6.0, 8.0, 10.0])
    assert logic.range_key(model) == expected

    fitted_prep = model.regressor_.named_steps["columntransformer"]
    del fitted_prep.feature_names_in_
    assert logic.range_key(model) == expected


@pytest.mark.parametrize(("bounds", "solid_sizes"), [
    ((2.0, 3.0), [2.0, 3.0]),
    ((2.0, 2.0), [2.0]),
    ((2.25, 2.75), [2.25, 2.75]),
    ((2.5, 2.5), [2.5]),
])
def test_engine_size_segments_join_at_inclusive_bounds(bounds, solid_sizes):
    curve = pd.DataFrame({"size": [1.0, 2.0, 3.0, 4.0], "pred": [6.0, 8.0, 10.0, 12.0]})
    points = logic.engine_size_segments(curve, bounds)
    assert points["in_range"].equals(points["size"].between(*bounds))

    solid = points[points.segment == "solid"]
    below = points[points.segment == "below"]
    above = points[points.segment == "above"]
    assert solid["size"].tolist() == solid_sizes
    assert below["size"].iloc[0] == 1.0
    assert above["size"].iloc[-1] == 4.0
    for dash_endpoint, solid_endpoint in [(below.iloc[-1], solid.iloc[0]), (above.iloc[0], solid.iloc[-1])]:
        assert dash_endpoint["size"] == solid_endpoint["size"]
        assert dash_endpoint["pred"] == solid_endpoint["pred"] == 2 * solid_endpoint["size"] + 4


def test_engine_size_segments_without_matching_range():
    curve = pd.DataFrame({"size": [1.0, 2.0], "pred": [6.0, 8.0]})
    points = logic.engine_size_segments(curve, None)
    assert not points.in_range.any()
    assert points.segment.tolist() == ["outside", "outside"]
    pd.testing.assert_frame_equal(points[["size", "pred"]], curve)


def test_group_predictions(df, model):
    spec = logic.vehicle_spec(df, *SILVERADO).adjust(vehicle_group="van")
    groups = sorted(df.vehicle_group.unique())
    predictions = logic.group_predictions(model, spec, groups)

    assert list(predictions.columns) == ["vehicle_group", "pred"]
    assert len(predictions) == 7
    assert predictions.vehicle_group.tolist() == groups
    expected = [logic.predict(model, spec.adjust(vehicle_group=group)) for group in groups]
    assert predictions.pred.tolist() == pytest.approx(expected)
    assert predictions.loc[predictions.vehicle_group == spec.effective.vehicle_group, "pred"].item() == pytest.approx(
        logic.predict(model, spec)
    )


def test_default_make_model(df):
    assert logic.default_make_model(df, "A") == ("Toyota", "Corolla")
    assert logic.default_make_model(df, "B") == ("Ford", "F-150 4X4")
    other = df.loc[df.make != "Toyota"]
    assert logic.default_make_model(other, "A") is None
    assert logic.default_make_model(other, "B") == ("Ford", "F-150 4X4")


def test_unusual_specs_silent_for_listed_variants(df):
    for make, model, year in [SILVERADO, ("Toyota", "Corolla", 2021), ("Ford", "F-150 4X4", 2021)]:
        for variant in logic.variants(df, make, model, year):
            assert logic.unusual_specs(df, logic.vehicle_spec(df, make, model, year, variant)) == []


def test_unusual_specs_silent_for_whole_catalogue(df):
    rows = df.drop_duplicates(["make", "model", "model_year", *KEY])
    flagged = []
    for row in rows.itertuples(index=False):
        variant = logic.Variant(*(getattr(row, field) for field in KEY))
        spec = logic.vehicle_spec(df, row.make, row.model, int(row.model_year), variant)
        if logic.unusual_specs(df, spec):
            flagged.append(spec.label)
    assert flagged == []


def test_unusual_specs_flags_impossible_combinations(df):
    spec = logic.vehicle_spec(df, *SILVERADO)
    engine = logic.unusual_specs(df, spec.adjust(cylinders=16, engine_size_l=1.0))
    assert engine and "16-cylinder" in engine[0]
    gearbox = logic.unusual_specs(df, spec.adjust(trans_type="M", gears=0))
    assert gearbox == ["Transmission M with 0 gears is not in the data (seen: [5, 6, 7])."]
    missing = logic.unusual_specs(df.loc[df.cylinders != 16], spec.adjust(cylinders=16))
    assert missing[0] == "No vehicle in the data has 16 cylinders."


def test_training_note(df):
    spec = logic.vehicle_spec(df, *SILVERADO)
    custom = spec.adjust(engine_size_l=7.0)
    suffix = (" in the training data, so the prediction is usually close to the measured value (◆). "
              "See Model information for overall accuracy.")
    assert logic.training_note(spec, spec) == "Vehicle A and Vehicle B are" + suffix
    assert logic.training_note(custom, spec) == "Vehicle B is" + suffix
    assert logic.training_note(spec, custom) == "Vehicle A is" + suffix
    assert logic.training_note(custom, custom) is None
