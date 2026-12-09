"""Vehicle selection, model inputs and comparison data for the fuel consumption app."""

import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, features, model_pipelines


class Variant(NamedTuple):
    """Identity and tie-break order of a catalogue variant."""

    engine_size_l: float
    cylinders: int
    transmission: str
    fuel_type: str
    vehicle_class: str


FUEL_NAMES = {"X": "Regular gasoline", "Z": "Premium gasoline", "D": "Diesel", "E": "E85"}
MODEL_NAMES = {
    "M1": "M1 – Single-variable baseline",
    "M2": "M2 – Full specification",
    "M3": "M3 – Without cylinders",
    "M4": "M4 – Log target",
    "M5": "M5 – Engine size × vehicle group interaction",
}
_VARIANT = list(Variant._fields)
_MODEL = config.ID_COLS


def load_data(path: str | Path = config.PROCESSED_FILE) -> pd.DataFrame:
    """Read the processed vehicle catalogue with its measured consumption."""
    return pd.read_csv(path)


def load_model(path: str | Path = config.MODELS_DIR / "best_model.pkl") -> Pipeline:
    """Load the fitted pipeline after importing its custom transformers."""
    return joblib.load(path)


@dataclass(frozen=True)
class ModelInfo:
    code: str
    name: str
    mae: float
    rmse: float
    r2: float
    group_rmse_mean: float | None
    group_rmse_std: float | None


def load_metrics(path: str | Path = config.RESULTS_DIR / "comparison.csv") -> pd.DataFrame:
    """Read the model comparison results."""
    return pd.read_csv(path)


def _optional_metric(value: object) -> float | None:
    if pd.isna(value) or not str(value).strip():
        return None
    return float(value)


def model_info(metrics: pd.DataFrame) -> ModelInfo:
    """Return test and optional GroupKFold metrics for the selected model."""
    flags = metrics.get("selected", pd.Series(False, index=metrics.index))
    selected = metrics.loc[flags.isin([True, "True"])]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one selected model in comparison metrics, found {len(selected)}.")

    row = selected.iloc[0]
    code = row["model"]
    return ModelInfo(
        code=code,
        name=MODEL_NAMES.get(code, code),
        mae=float(row["MAE"]),
        rmse=float(row["RMSE"]),
        r2=float(row["R2"]),
        group_rmse_mean=_optional_metric(row.get("Group_RMSE_mean")),
        group_rmse_std=_optional_metric(row.get("Group_RMSE_std")),
    )


def makes(df: pd.DataFrame) -> list[str]:
    return sorted(df["make"].unique())


def models_of(df: pd.DataFrame, make: str) -> list[str]:
    return sorted(df.loc[df["make"] == make, "model"].unique())


def _model_rows(df: pd.DataFrame, make: str, model: str) -> pd.DataFrame:
    return df.loc[(df["make"] == make) & (df["model"] == model)]


def years_of(df: pd.DataFrame, make: str, model: str) -> list[int]:
    return sorted(_model_rows(df, make, model)["model_year"].unique().tolist())


def variants(df: pd.DataFrame, make: str, model: str, year: int) -> list[Variant]:
    rows = _model_rows(df, make, model)
    keys = rows.loc[rows["model_year"] == year, _VARIANT].drop_duplicates()
    return sorted(Variant(*values) for values in keys.itertuples(index=False, name=None))


def variant_label(v: Variant) -> str:
    return f"{v.engine_size_l:.1f}L · {v.cylinders} cyl · {v.transmission} · {FUEL_NAMES[v.fuel_type]}"


def _default_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rank within each model-year using the variant's full model history."""
    counts = rows.groupby(_MODEL + _VARIANT)["model_year"].transform("nunique")
    ranked = rows.assign(year_count=counts).sort_values(
        ["year_count", *_VARIANT], ascending=[False] + [True] * len(_VARIANT)
    )
    return ranked.drop_duplicates(_MODEL + ["model_year"]).drop(columns="year_count")


def _variant_from_row(row: pd.Series) -> Variant:
    return Variant(*row[_VARIANT])


def default_variant(df: pd.DataFrame, make: str, model: str, year: int) -> Variant:
    defaults = _default_rows(_model_rows(df, make, model))
    return _variant_from_row(defaults.loc[defaults["model_year"] == year].iloc[0])


@dataclass(frozen=True)
class Specifications:
    """The six editable raw inputs to the prediction pipeline."""

    engine_size_l: float
    cylinders: int
    trans_type: str
    gears: int
    fuel_type: str
    vehicle_group: str


@lru_cache(maxsize=2048)
def _variant_specs(v: Variant) -> Specifications:
    row = pd.DataFrame([v._asdict()])
    derived = features.group_vehicle_class(features.parse_transmission(row)).iloc[0]
    return Specifications(v.engine_size_l, v.cylinders, derived.trans_type,
                          int(derived.gears), v.fuel_type, derived.vehicle_group)


@dataclass(frozen=True)
class VehicleSpec:
    make: str
    model: str
    year: int
    variant: Variant
    effective: Specifications
    variant_measurement: float | None

    @property
    def customised(self) -> bool:
        return self.effective != _variant_specs(self.variant)

    @property
    def measured(self) -> float | None:
        return None if self.customised else self.variant_measurement

    @property
    def label(self) -> str:
        if self.customised:
            return f"Custom vehicle (based on {self.make} {self.model} {self.year})"
        return f"{self.make} {self.model} ({self.effective.engine_size_l:.1f}L)"

    def adjust(self, **changes) -> "VehicleSpec":
        """Return a copy with the specified editable fields changed."""
        return replace(self, effective=replace(self.effective, **changes))


def _vehicle_from_row(row: pd.Series) -> VehicleSpec:
    v = _variant_from_row(row)
    value = row[config.TARGET]
    return VehicleSpec(row.make, row.model, int(row.model_year), v, _variant_specs(v),
                       float(value) if pd.notna(value) else None)


def vehicle_spec(df: pd.DataFrame, make: str, model: str, year: int,
                 variant: Variant | None = None) -> VehicleSpec:
    """Look up a selected variant and its measurement, defaulting by year count."""
    if variant is None:
        variant = default_variant(df, make, model, year)
    rows = _model_rows(df, make, model)
    matches = rows[_VARIANT].eq(list(variant)).all(axis=1)
    return _vehicle_from_row(rows.loc[(rows["model_year"] == year) & matches].iloc[0])


def build_features(spec: VehicleSpec) -> pd.DataFrame:
    """Build the raw one-row input in training column order."""
    row = dict(vars(spec.effective), model_year=spec.year)
    return pd.DataFrame([row], columns=model_pipelines.BASE_FEATURES)


def predict(model: Pipeline, spec_or_df: VehicleSpec | pd.DataFrame) -> float | np.ndarray:
    """Return L/100 km as a scalar for one row, or an array for several."""
    frame = build_features(spec_or_df) if isinstance(spec_or_df, VehicleSpec) else spec_or_df
    values = model.predict(frame)
    return float(values[0]) if len(values) == 1 else values


def _sweep_predictions(model, spec: VehicleSpec, column: str, values: list) -> float | np.ndarray:
    if not values:
        return np.array([], dtype=float)
    frame = build_features(spec).reindex([0] * len(values)).assign(**{column: values})
    return predict(model, frame)


def engine_size_curve(model, spec: VehicleSpec, sizes: Iterable[float]) -> pd.DataFrame:
    """Predict at each engine size using the vehicle's other effective specifications."""
    sizes = list(sizes)
    return pd.DataFrame({"size": sizes, "pred": _sweep_predictions(model, spec, "engine_size_l", sizes)})


def range_key(model) -> str:
    """Choose the catalogue grouping based on the fitted model's raw inputs."""
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return "cylinders" if "cylinders" in names else "vehicle_group"

    for _, step in getattr(model, "steps", ()):
        if isinstance(step, ColumnTransformer):
            for _, transformer, columns in step.transformers_:
                if transformer == "drop":
                    continue
                if isinstance(columns, str):
                    columns = [columns]
                if isinstance(columns, (list, tuple, np.ndarray, pd.Index)) and "cylinders" in columns:
                    return "cylinders"
    return "vehicle_group"


def data_range(spec: VehicleSpec, df: pd.DataFrame, by: str = "cylinders") -> tuple[float, float] | None:
    """Return the inclusive catalogue engine-size range for the effective specification."""
    sizes = df.loc[df[by] == getattr(spec.effective, by), "engine_size_l"].dropna()
    return None if sizes.empty else (float(sizes.min()), float(sizes.max()))


def engine_size_segments(curve: pd.DataFrame, bounds: tuple[float, float] | None) -> pd.DataFrame:
    """Mark inclusive range membership and share endpoints between adjacent segments."""
    points = curve.sort_values("size", ignore_index=True)
    if bounds is None or points.empty:
        return points.assign(in_range=False, segment="outside")

    lower, upper = bounds
    sizes = points["size"]
    # Insert off-grid boundaries on the plotted line without adding model predictions.
    missing = sorted({lower, upper}.difference(sizes))
    missing = [size for size in missing if sizes.iloc[0] < size < sizes.iloc[-1]]
    if missing:
        endpoints = pd.DataFrame({"size": missing, "pred": np.interp(missing, sizes, points["pred"])})
        points = pd.concat([points, endpoints], ignore_index=True).sort_values("size")

    sizes = points["size"]
    points = points.assign(in_range=sizes.between(lower, upper))
    segments = [points.loc[points["in_range"]].assign(segment="solid")]
    if (sizes < lower).any():
        segments.append(points.loc[sizes <= lower].assign(segment="below"))
    if (sizes > upper).any():
        segments.append(points.loc[sizes >= upper].assign(segment="above"))
    return pd.concat(segments, ignore_index=True)


def group_predictions(model, spec: VehicleSpec, groups: Iterable[str]) -> pd.DataFrame:
    """Predict once per group using the vehicle's other effective specifications."""
    groups = list(groups)
    return pd.DataFrame({"vehicle_group": groups,
                         "pred": _sweep_predictions(model, spec, "vehicle_group", groups)})


def peer_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Build a reusable catalogue of each model's default in its own latest year."""
    defaults = _default_rows(df)
    latest = defaults.groupby(_MODEL)["model_year"].transform("max")
    return features.group_vehicle_class(defaults.loc[defaults["model_year"] == latest])


def peer_vehicles(df: pd.DataFrame, spec: VehicleSpec, exclude_models: set[tuple[str, str]],
                  n: int = 3, *, defaults: pd.DataFrame | None = None) -> list[VehicleSpec]:
    """Find the nearest same-group models, optionally using precomputed defaults."""
    if defaults is None:
        defaults = peer_defaults(df)
    excluded = exclude_models | {(spec.make, spec.model)}
    candidates = defaults.loc[
        (defaults["vehicle_group"] == spec.effective.vehicle_group)
        & ~pd.MultiIndex.from_frame(defaults[_MODEL]).isin(excluded)
    ]
    # Engine sizes are in tenths of a litre. Preserve ties across either side of the target.
    distance = (candidates["engine_size_l"] - spec.effective.engine_size_l).abs().round(1)
    nearest = candidates.assign(distance=distance).sort_values(["distance", *_MODEL]).head(n)
    return [_vehicle_from_row(row) for _, row in nearest.iterrows()]


def merge_peers(peers_a: Iterable[VehicleSpec], peers_b: Iterable[VehicleSpec]) -> list[VehicleSpec]:
    return list({(p.make, p.model): p for p in [*peers_a, *peers_b]}.values())


DEFAULT_PAIR = {"A": ("Toyota", "Corolla"), "B": ("Ford", "F-150 4X4")}  # both in fuel_clean.csv


def default_make_model(df: pd.DataFrame, key: str) -> tuple[str, str] | None:
    """Return the preset make and model for a selector, or None if the catalogue lacks it."""
    make, model = DEFAULT_PAIR[key]
    if ((df["make"] == make) & (df["model"] == model)).any():
        return make, model
    return None


def unusual_specs(df: pd.DataFrame, spec: VehicleSpec) -> list[str]:
    """Return human-readable warnings for spec combinations not seen in the catalogue."""
    e = spec.effective
    warnings = []
    bounds = data_range(spec, df, by="cylinders")
    if bounds is None:
        warnings.append(f"No vehicle in the data has {e.cylinders} cylinders.")
    elif not bounds[0] <= e.engine_size_l <= bounds[1]:
        warnings.append(f"{e.cylinders}-cylinder engines in the data range from "
                        f"{bounds[0]:.1f} to {bounds[1]:.1f} L.")
    pairs = df[["trans_type", "gears"]].drop_duplicates()
    if not ((pairs["trans_type"] == e.trans_type) & (pairs["gears"] == e.gears)).any():
        seen = sorted(pairs.loc[pairs["trans_type"] == e.trans_type, "gears"].tolist())
        warnings.append(f"Transmission {e.trans_type} with {e.gears} gears is not in the data "
                        f"(seen: {seen}).")
    return warnings


def training_note(spec_a: VehicleSpec, spec_b: VehicleSpec) -> str | None:
    """Name the selected vehicles that are uncustomised catalogue rows, if any."""
    in_data = [key for key, spec in (("A", spec_a), ("B", spec_b)) if spec.measured is not None]
    if not in_data:
        return None
    who = " and ".join(f"Vehicle {key}" for key in in_data)
    verb = "are" if len(in_data) > 1 else "is"
    return (f"{who} {verb} in the training data, so the prediction is usually close to "
            "the measured value (◆). See Model information for overall accuracy.")


def comparison_values(pred_a: float, pred_b: float) -> tuple[float, float | None]:
    """Return signed B minus A in L/100 km and as a percentage of A."""
    diff = pred_b - pred_a
    return diff, (100 * diff / pred_a if pred_a else None)


def comparison_sentence(pred_a: float, pred_b: float) -> str:
    diff, percent = comparison_values(pred_a, pred_b)
    if round(diff, 1) == 0:
        return "A and B use the same amount of fuel."
    direction = "more" if diff > 0 else "less"
    suffix = f" ({percent:+.0f}%)" if percent is not None else ""
    return f"B uses {abs(diff):.1f} L/100 km {direction} than A{suffix}"


def chart1_frame(spec_a: VehicleSpec, spec_b: VehicleSpec, pred_a: float, pred_b: float,
                 peers_a: Iterable[VehicleSpec] = (), peers_b: Iterable[VehicleSpec] = ()) -> pd.DataFrame:
    """One row per bar, with a separate measured value for the selected vehicles' markers."""
    rows = [
        ("A", spec_a.label, pred_a, spec_a.measured),
        ("B", spec_b.label, pred_b, spec_b.measured),
    ]
    rows.extend(("Peer", peer.label, peer.measured, peer.measured)
                for peer in merge_peers(peers_a, peers_b))
    frame = pd.DataFrame(rows, columns=["role", "label", "consumption", "measured"])
    if spec_a.label == spec_b.label:
        frame.loc[:1, "label"] = [f"A · {spec_a.label}", f"B · {spec_b.label}"]
    return frame.sort_values("consumption", kind="stable", ignore_index=True)
