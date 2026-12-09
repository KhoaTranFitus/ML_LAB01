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
        preset = logic.default_make_model(df, key)
        make_index = makes.index(preset[0]) if preset else int(key == "B" and len(makes) > 1)
        make = st.selectbox("Make", makes, index=make_index, placeholder="Type to search…", key=f"{key}-make")
        models = logic.models_of(df, make)
        model_index = models.index(preset[1]) if preset and make == preset[0] else 0
        model = st.selectbox("Model", models, index=model_index, placeholder="Type to search…",
                             key=f"{key}-{make}-model")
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
        if spec.customised:
            for msg in logic.unusual_specs(df, spec):
                st.warning(msg + " The prediction is an extrapolation.", icon="⚠️")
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
    note = logic.training_note(spec_a, spec_b)
    if note:
        st.caption(note)


def render_chart_engine_size(model, df, spec_a, spec_b):
    """Plot engine-size trends for both vehicles and group predictions for A."""
    st.subheader("② Trend by engine size")
    engine_tab, group_tab = st.tabs(["By engine size", "By vehicle group"])
    prediction_title = "Predicted consumption (L/100 km)"

    with engine_tab:
        sizes = [tenths / 10 for tenths in range(10, 81)]
        by = logic.range_key(model)
        curve_rows = []
        marker_rows = []
        for role, spec in [("A", spec_a), ("B", spec_b)]:
            curve = logic.engine_size_curve(model, spec, sizes)
            segments = logic.engine_size_segments(curve, logic.data_range(spec, df, by=by))
            curve_rows.extend(segments.assign(role=role).to_dict("records"))
            marker_rows.append({"role": role, "label": spec.label,
                                "size": spec.effective.engine_size_l, "pred": logic.predict(model, spec)})

        x = alt.X("size:Q", title="Engine size (L)", scale=alt.Scale(domain=[1, 8]))
        y = alt.Y("pred:Q", title=prediction_title, scale=alt.Scale(zero=False))
        color = alt.Color("role:N", title="Vehicle", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())))
        curves = alt.Chart(alt.Data(values=curve_rows)).encode(x=x, y=y, color=color)
        lines = curves.mark_line().encode(
            detail="segment:N", order="size:Q",
            strokeDash=alt.condition(alt.datum.segment == "solid", alt.value([1, 0]), alt.value([5, 4])),
        )
        singletons = curves.transform_filter(alt.datum.segment == "solid").transform_joinaggregate(
            points="count()", groupby=["role"],
        ).transform_filter(alt.datum.points == 1).mark_point(filled=True, size=20)
        # Only colour encodes `role` as a field: `legend=None` on another channel of the same field
        # removes the merged "Vehicle" legend. B is drawn smaller and on top so both markers stay visible.
        markers = alt.Chart(alt.Data(values=marker_rows)).mark_point(
            filled=True, stroke="white", opacity=1, shape="circle",
        ).encode(
            x=x, y=y, color=color,
            size=alt.condition(alt.datum.role == "A", alt.value(160), alt.value(90)),
            order="role:N",
            tooltip=[alt.Tooltip("role:N", title="Vehicle"), alt.Tooltip("label:N", title="Selection"),
                     alt.Tooltip("size:Q", title="Engine size (L)", format=".1f"),
                     alt.Tooltip("pred:Q", title=prediction_title, format=".1f")],
        )
        st.altair_chart((lines + singletons + markers).properties(width="container"))
        basis = "number of cylinders" if by == "cylinders" else "vehicle group"
        st.caption("Each line: predicted consumption as engine size changes, other specs fixed. "
                   "Solid = within data range, dashed = extrapolation.")
        with st.expander("How to read this chart"):
            st.markdown(
                "- **Slope**: how much consumption rises per extra litre of engine size.\n"
                "- **Vertical gap between lines**: difference caused by the other specs "
                "(vehicle group, fuel, transmission, cylinders, gears, year). With M5 each vehicle "
                "group has its own slope, so the gap can change along the axis.\n"
                "- **Horizontal gap between markers**: difference caused by engine size.\n"
                f"- **Solid part**: engine sizes seen in the data for the same {basis} "
                "(a dot if only one size exists); **dashed part**: the model extrapolates."
            )

    with group_tab:
        groups = sorted(df["vehicle_group"].unique())
        predictions = logic.group_predictions(model, spec_a, groups)
        predictions["label"] = predictions["vehicle_group"].map(lambda group: GROUP_NAMES.get(group, group))
        base = alt.Chart(predictions).encode(
            y=alt.Y("label:N", title="Vehicle group", sort="x"),
            x=alt.X("pred:Q", title=prediction_title),
        )
        bars = base.mark_bar().encode(
            color=alt.condition(alt.datum.vehicle_group == spec_a.effective.vehicle_group,
                                alt.value(COLOR_A), alt.value("#D3D3D3")),
            tooltip=[alt.Tooltip("label:N", title="Vehicle group"),
                     alt.Tooltip("pred:Q", title=prediction_title, format=".1f")],
        )
        values = base.mark_text(align="left", dx=4, color="#222222").encode(
            text=alt.Text("pred:Q", format=".1f"),
        )
        st.altair_chart((bars + values).properties(width="container", height=alt.Step(32)))
        st.caption("Vehicle A's specs with only the vehicle group changed. Highlighted bar: A's actual group.")


def render_model_error():
    info = logic.model_info(st.cache_data(logic.load_metrics)())
    st.write(f"Mean model error: ±{info.mae:.2f} L/100 km")
    with st.expander("Model information", expanded=False):
        st.write(info.name)
        st.write(f"Test set R²: {info.r2:.3f}")
        st.write(f"Test set RMSE: {info.rmse:.2f} L/100 km")
        st.write(f"Test set MAE: {info.mae:.2f} L/100 km")
        if info.group_rmse_mean is not None and info.group_rmse_std is not None:
            st.write(f"GroupKFold RMSE: {info.group_rmse_mean:.2f} ± {info.group_rmse_std:.2f} L/100 km")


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
    diff, _ = logic.comparison_values(pred_a, pred_b)
    diff = round(diff, 1) + 0.0  # avoid showing "-0.0"
    m_a, m_b = st.columns(2)
    m_a.metric(":blue[Vehicle A]", f"{pred_a:.1f} L/100 km", help=spec_a.label)
    m_b.metric(":orange[Vehicle B]", f"{pred_b:.1f} L/100 km", help=spec_b.label,
               delta=f"{diff:+.1f} L/100 km vs A", delta_color="inverse" if diff else "off")
    st.write(logic.comparison_sentence(pred_a, pred_b))
    render_chart_vehicles(spec_a, spec_b, pred_a, pred_b)
    render_chart_engine_size(model, df, spec_a, spec_b)
    render_model_error()
