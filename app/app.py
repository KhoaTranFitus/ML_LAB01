"""Fuel Consumption Comparison.

Run: streamlit run app/app.py
"""

import sys
from pathlib import Path

import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if sys.path[0] != str(ROOT):
    sys.path.insert(0, str(ROOT))

from app import logic


COLOR_A = "#2166AC"
COLOR_B = "#A44713"
COLORS = {"A": COLOR_A, "B": COLOR_B}
TRANS_NAMES = {
    "A": "Automatic (A)",
    "AS": "Automatic with select shift (AS)",
    "AM": "Automated manual (AM)",
    "AV": "Continuously variable – CVT (AV)",
    "M": "Manual (M)",
}
GROUP_NAMES = {
    "small_car": "Small car", "large_car": "Large car", "wagon": "Wagon",
    "suv_small": "Small SUV", "suv_standard": "Standard SUV", "pickup": "Pickup", "van": "Van",
}

load_data = st.cache_data(logic.load_data)
load_model = st.cache_resource(logic.load_model)
load_peer_defaults = st.cache_data(logic.peer_defaults)


def vehicle_selector(key, column):
    """Render one selector and retain its effective specification for the charts."""
    with column:
        st.markdown(f'<h3 style="color:{COLORS[key]}">Vehicle {key}</h3>', unsafe_allow_html=True)
        makes = logic.makes(df)
        make = st.selectbox("Make", makes, index=int(key == "B" and len(makes) > 1), key=f"{key}-make")
        model = st.selectbox("Model", logic.models_of(df, make), key=f"{key}-{make}-model")
        years = logic.years_of(df, make, model)
        year = st.selectbox("Year", years, index=len(years) - 1, disabled=len(years) == 1,
                            key=f"{key}-{make}-{model}-year")
        options = logic.variants(df, make, model, year)
        selection = (key, make, model, year)
        note = st.empty()
        with st.expander("Adjust specifications", expanded=False):
            variant = options[0]
            if len(options) > 1:
                variant = st.selectbox(
                    "Variant", options, index=options.index(logic.default_variant(df, make, model, year)),
                    format_func=logic.variant_label, key=f"{selection}-variant",
                )
                note.caption(f"This model has {len(options)} variants. Using {logic.variant_label(variant)}. "
                             "Change it under Adjust specifications.")

            spec = logic.vehicle_spec(df, make, model, year, variant)
            base = spec.effective
            prefix = f"{selection}-{variant}"

            def choose(label, values, current, format_func=str):
                return st.selectbox(label, values, index=values.index(current),
                                    format_func=format_func, key=f"{prefix}-{label}")

            spec = spec.adjust(
                engine_size_l=round(st.slider("Engine size (L)", 1.0, 8.0, base.engine_size_l, 0.1,
                                              key=f"{prefix}-engine"), 1),
                cylinders=choose("Cylinders", sorted(df["cylinders"].unique().tolist()), base.cylinders),
                trans_type=choose("Transmission type", list(TRANS_NAMES), base.trans_type, TRANS_NAMES.get),
                gears=choose("Gears", sorted(df["gears"].unique().tolist()), base.gears),
                fuel_type=choose("Fuel", list(logic.FUEL_NAMES), base.fuel_type,
                                 lambda code: f"{logic.FUEL_NAMES[code]} ({code})"),
                vehicle_group=choose("Vehicle group", list(GROUP_NAMES), base.vehicle_group, GROUP_NAMES.get),
            )
    st.session_state[f"vehicle_{key}"] = spec
    return spec


def render_chart_vehicles(spec_a, spec_b, pred_a, pred_b):
    """Plot selected predictions and measurements alongside nearest measured peers."""
    excluded = {(spec_a.make, spec_a.model), (spec_b.make, spec_b.model)}
    defaults = load_peer_defaults(df)
    peers_a = logic.peer_vehicles(df, spec_a, excluded, defaults=defaults)
    peers_b = logic.peer_vehicles(df, spec_b, excluded, defaults=defaults)
    frame = logic.chart1_frame(spec_a, spec_b, pred_a, pred_b, peers_a, peers_b)

    base = alt.Chart(frame).encode(
        y=alt.Y("label:N", sort=frame["label"].tolist(), title=None,
                axis=alt.Axis(labelLimit=360)),
    )
    axis_title = "L/100 km"
    bars = base.mark_bar().encode(
        x=alt.X("consumption:Q", title=axis_title),
        color=alt.Color("role:N", legend=None, scale=alt.Scale(
            domain=["A", "B", "Peer"], range=[COLOR_A, COLOR_B, "#D3D3D3"])),
        tooltip=[alt.Tooltip("label:N", title="Vehicle"), alt.Tooltip("consumption:Q", title=axis_title, format=".1f")],
    )
    selected = base.transform_filter(alt.datum.role != "Peer")
    markers = selected.transform_filter("isValid(datum.measured)").mark_point(
        shape="diamond", filled=True, color="#222222", stroke="white", size=110, opacity=1,
    ).encode(x=alt.X("measured:Q", title=axis_title),
             tooltip=[alt.Tooltip("measured:Q", title="Measured (L/100 km)", format=".1f")])
    values = selected.mark_text(align="left", dx=5, color="white").encode(
        x=alt.datum(0), text=alt.Text("consumption:Q", format=".1f"),
    )
    st.altair_chart((bars + values + markers).properties(width="container", height=alt.Step(32)))
    st.caption("Solid bars: model prediction. ◆: measured. Grey bars: measured values of vehicles in the same group.")
    if spec_a.measured is not None or spec_b.measured is not None:
        st.caption("This vehicle is in the training data, so the prediction is usually close to the measured value; "
                   "see Model information for the model's overall accuracy.")


def render_chart_engine_size(model, df, spec_a, spec_b):
    """R18 – chart ② (docs/app_design.md §4.2). TODO(R18)."""


def render_model_error():
    """R19 – error line + model info (§4.4). TODO(R19)."""


st.set_page_config(page_title="Fuel Consumption Comparison", layout="wide")
st.title("Fuel Consumption Comparison")
df = load_data()
model = load_model()
left, middle, right = st.columns([1, 2, 1])
spec_a = vehicle_selector("A", left)
spec_b = vehicle_selector("B", right)
with middle:
    st.subheader("① Comparison by vehicle")
    pred_a, pred_b = logic.predict(model, spec_a), logic.predict(model, spec_b)
    st.write(logic.comparison_sentence(pred_a, pred_b))
    render_chart_vehicles(spec_a, spec_b, pred_a, pred_b)
    render_chart_engine_size(model, df, spec_a, spec_b)
    render_model_error()
