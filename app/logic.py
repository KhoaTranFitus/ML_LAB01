"""Vehicle selection, model inputs and comparison data for the fuel consumption app."""

import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, NamedTuple

import joblib
import numpy as np
import pandas as pd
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
_VARIANT = list(Variant._fields)
_MODEL = config.ID_COLS


def load_data(path: str | Path = config.PROCESSED_FILE) -> pd.DataFrame:
    """Read the processed vehicle catalogue with its measured consumption."""
    return pd.read_csv(path)


def load_model(path: str | Path = config.MODELS_DIR / "best_model.pkl") -> Pipeline:
    """Load the fitted pipeline after importing its custom transformers."""
    return joblib.load(path)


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
