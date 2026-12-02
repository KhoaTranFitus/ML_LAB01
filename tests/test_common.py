import pandas as pd
import pytest

from src import config
from src.common import get_feature_lists, load_raw, preprocess, split
from src.features import HYBRID_PATTERN, group_vehicle_class, parse_transmission


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def clean(raw):
    # save=False: tests must not overwrite files in data/processed and results
    return preprocess(raw, save=False)


def test_load_raw_years(raw):
    assert sorted(raw["model_year"].unique()) == config.YEARS


def test_no_leakage_columns(clean):
    assert not set(config.LEAKAGE_COLS) & set(clean.columns)


def test_target_not_null(clean):
    assert clean[config.TARGET].notna().all()


def test_no_full_duplicates(clean):
    assert not clean.duplicated().any()


def test_no_hybrid(clean):
    assert not clean["model"].str.contains(HYBRID_PATTERN, case=False, regex=True).any()
    assert "is_hybrid" not in clean.columns


def test_rare_fuels_at_least_one_percent(clean):
    shares = clean["fuel_type"].value_counts(normalize=True)
    for fuel in ["E", "N"]:
        if fuel in shares:
            assert shares[fuel] >= 0.01


def test_split_ratio_and_reproducible(clean):
    first = split(clean)
    second = split(clean)
    X_train, X_test = first[0], first[1]
    assert len(X_test) / (len(X_train) + len(X_test)) == pytest.approx(0.2, abs=0.005)
    for a, b in zip(first, second):
        assert a.equals(b)


def test_split_excludes_columns(clean):
    X_train = split(clean)[0]
    for col in ["make", "model", "transmission", "vehicle_class", config.TARGET]:
        assert col not in X_train.columns


def test_feature_lists_match_split(clean):
    numeric, categorical, binary = get_feature_lists()
    assert set(numeric + categorical + binary) == set(split(clean)[0].columns)


@pytest.mark.parametrize("code, expected", [
    ("AS8", ("AS", 8, 0)),
    ("M6", ("M", 6, 0)),
    ("AV", ("AV", 0, 1)),
    ("AV7", ("AV", 7, 1)),
    (" AM7 ", ("AM", 7, 0)),
])
def test_parse_transmission(code, expected):
    row = parse_transmission(pd.DataFrame({"transmission": [code]})).iloc[0]
    assert (row["trans_type"], row["gears"], row["is_cvt"]) == expected


@pytest.mark.parametrize("code", ["X5", "A", "8AS", ""])
def test_parse_transmission_invalid(code):
    row = parse_transmission(pd.DataFrame({"transmission": [code]})).iloc[0]
    assert pd.isna(row["trans_type"]) and pd.isna(row["gears"])


def test_every_vehicle_class_has_group(raw, clean):
    assert group_vehicle_class(raw)["vehicle_group"].notna().all()
    assert clean["vehicle_group"].notna().all()


@pytest.mark.parametrize("name, group", [
    ("Sport utility vehicle: Small", "suv_small"),
    ("  SUV:  Standard ", "suv_standard"),
    ("Pickup truck: Small", "pickup"),
    ("Minivan", "van"),
    ("Subcompact", "small_car"),
    ("Mid-size", "large_car"),
    ("Station wagon: Mid-size", "wagon"),
])
def test_group_vehicle_class(name, group):
    out = group_vehicle_class(pd.DataFrame({"vehicle_class": [name]}))
    assert out["vehicle_group"].iloc[0] == group


def test_group_vehicle_class_unknown():
    with pytest.raises(ValueError):
        group_vehicle_class(pd.DataFrame({"vehicle_class": ["Spaceship"]}))
