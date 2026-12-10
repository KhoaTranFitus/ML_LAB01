# App Design: Fuel Consumption Comparison

Design of the Streamlit app that satisfies section 3.4 of the assignment.

## 1. Goal

The user picks **two vehicles**, sees the predicted fuel consumption (L/100 km) of each, and learns **which one uses more fuel and why**.

| Assignment requirement (section 3.4) | How the app meets it |
|---|---|
| Enter new data or adjust parameters to get a prediction | Vehicle selector and "Adjust specifications" panel (section 3) |
| Display results clearly | Chart ① comparison by vehicle name (section 4.1) |
| Charts that show how features affect the prediction | Chart ② trend by engine size (section 4.2); vehicle-group tab (section 4.3, optional) |
| (Optional) Model performance metrics | Mean-error line and "Model information" panel (section 4.4) |

## 2. Layout

Streamlit with `st.columns([1, 2, 1])`.

```
┌──────────────┬────────────────────────────────────┬──────────────┐
│  VEHICLE A   │  ① Comparison by vehicle            │  VEHICLE B   │
│              │     B uses 2.3 L/100 km more (+26%)  │              │
│ [Make   ▼]   │     [bar chart: A and B highlighted, │ [Make   ▼]   │
│ [Model  ▼]   │      same-group vehicles as context] │ [Model  ▼]   │
│ [Year   ▼]   │                                    │ [Year   ▼]   │
│              │  ② Trend by engine size              │              │
│ Variant:     │     [2 lines A, B + 2 markers]       │ Variant:     │
│ 2.0L·4·AS8   │     (secondary tab: by group)        │ 5.3L·8·A8    │
│              │                                    │              │
│ ▸ Adjust     │  Mean model error:                   │ ▸ Adjust     │
│   specs      │  ±0.x L/100 km                       │   specs      │
│              │  ▸ Model information                 │              │
└──────────────┴────────────────────────────────────┴──────────────┘
```

The two side columns are an **identical vehicle selector**: write one function and call it twice with different `key` values. The middle column holds results and charts.

Colours are fixed across the whole app: **one colour for vehicle A, one for vehicle B**, used consistently in the selector, chart ① and chart ②.

## 3. Vehicle selector

### 3.1 Three required inputs

| # | Input | Widget | Source |
|---|---|---|---|
| 1 | Make | `st.selectbox` (type to search) | `make` |
| 2 | Model | Only models of the selected make | `model` |
| 3 | Year | Only years in which that model exists; auto-selected if there is just one | `model_year` |

Once all three are chosen a result is shown. All specifications come from `data/processed/fuel_clean.csv`.

### 3.2 Default variant

21% of (make, model, year) combinations have several variants (for example, the 2021 Chevrolet Silverado 4WD has 7 variants, with measured consumption of 10.0–14.1 L/100 km). The data has **no sales figures**, so the "most popular" variant cannot be determined. The app picks a **default variant** by rule; each step breaks ties left by the previous one:

1. The variant (same `engine_size_l`, `cylinders`, `transmission`, `fuel_type`, `vehicle_class`) that **appears in the most years** for that model.
2. The variant with the **smallest engine size**.
3. The first variant in the list.

Show below the selector: *"This model has 7 variants. Using 2.7L · 4 cylinders · A8. Change it under Adjust specifications."* Do not use the words "most popular".

### 3.3 Adjust specifications (`st.expander`, collapsed)

| Parameter | Default | Notes |
|---|---|---|
| Variant | Per section 3.2 | Shown only if there is more than one variant; sorted by engine size; label format `2.7L · 4 cyl · A8 · Regular gasoline` |
| Engine size (L) | From the variant | Slider 1.0–8.0, step 0.1 |
| Cylinders | From the variant | Only values present in the data |
| Transmission type, gears | From the variant | Readable names: Automatic (A), Automatic with select shift (AS), Automated manual (AM), Continuously variable – CVT (AV), Manual (M) |
| Fuel | From the variant | Regular gasoline (X), Premium gasoline (Z), Diesel (D), E85 (E) |
| Vehicle group | From the variant | Small car, Large car, Wagon, Small SUV, Standard SUV, Pickup, Van |

When the user **changes any parameter** other than the variant, the label becomes *"Custom vehicle (based on …)"* and the measured value is no longer shown.

## 4. Middle column

### 4.1 Chart ① – Comparison by vehicle (results display)

Horizontal bar chart, one row per vehicle, axis in L/100 km.

- **Vehicles A and B:** a **predicted** bar in the vehicle's colour, plus a ◆ marker at the **measured** value if the vehicle exists in the data and has not been customised. Print the value on the bar (e.g. `8.9`).
- **Context vehicles:** for each of A and B, take **3 other vehicles in the same `vehicle_group`**, latest year available, closest engine size (using each model's default variant). Show the **measured** value in light grey. Never reuse the model of A or B.
- Row label: vehicle name with engine size, e.g. `Honda CR-V (1.5L)`.
- Sort rows by L/100 km ascending.
- Caption: *"Solid bars: model prediction. ◆: measured. Grey bars: measured values of vehicles in the same group."*

Above the chart, a comparison sentence based on the predictions: *"B uses 2.3 L/100 km more than A (+26%)"*.

If a selected vehicle exists in the data and is not customised, add a small note below the chart naming it: *"Vehicle A has a measured value (◆) in the dataset. See Model information for overall accuracy."* (or *"Vehicle B has …"* / *"Vehicle A and Vehicle B have …"*).

### 4.2 Chart ② – Trend by engine size (how a feature affects the prediction)

- **X axis:** engine size 1.0–8.0 L. **Y axis:** predicted consumption (L/100 km).
- **Line A:** keep every specification of vehicle A, vary only the engine size, and call `model.predict()` for each value (step 0.1 L). **Line B:** the same for vehicle B.
- **Two markers:** the actual position of vehicle A and vehicle B on their own lines.
- **Solid / dashed:** engine sizes inside the [min, max] range of vehicles with the same cylinder count in the data are drawn solid; outside that range (a combination of engine size and cylinders not present in the data) they are dashed. If the main model does not use `cylinders` (M3), use the [min, max] engine-size range of the same `vehicle_group` instead.
- Caption below the chart: *"Slope of a line: how engine size affects consumption. Vertical gap between the lines: difference due to the other specs (vehicle group, fuel, transmission, cylinders, gears, year). Lines of different vehicle groups can have different slopes, so the gap may change with engine size. Horizontal gap between the markers: the difference caused by engine size. Solid part of a line: engine sizes within the range seen in the data for the same number of cylinders (a dot if the data has only one size); dashed part: outside that range, where the model extrapolates."* If the main model does not use `cylinders`, the last sentence says "vehicle group" instead of "number of cylinders".

The chart does not read model coefficients; it only calls `predict()`, so it works with any main model (M1–M5).

### 4.3 Secondary tab – Prediction by vehicle group (optional)

Placed next to chart ② with `st.tabs(["By engine size", "By vehicle group"])`.

- Bar chart with 7 bars, one per `vehicle_group`. Each bar is the prediction when every specification of **vehicle A** is kept and only the vehicle group changes.
- The bar for vehicle A's actual group is highlighted.
- Shows the effect of a categorical feature, complementing chart ② (a numeric feature).

### 4.4 Error and model information

- Main line: *"Mean model error: ±{MAE} L/100 km"*, with MAE taken from the test set.
- `st.expander("Model information")`, collapsed: name of the main model (e.g. `M2 – Full specification`), R², RMSE and MAE on the test set, and the GroupKFold RMSE if `comparison.csv` contains it.
- Read from `results/comparison.csv`; never hard-code.

## 5. Data and files

| File | Used for |
|---|---|
| `data/processed/fuel_clean.csv` | Makes, models, years and variants; measured values; context vehicles in chart ①; engine-size ranges in chart ② |
| `models/best_model.pkl` | Predictions |
| `results/comparison.csv` | Model error and metrics |

**Requirements for `best_model.pkl`** (agreed with the model-selection step in [model_design.md](model_design.md)):
- A `sklearn.pipeline.Pipeline` (one-hot `ColumnTransformer` + `LinearRegression`) that accepts a DataFrame with the same column names as at training time and returns L/100 km.
- If the main model is **M4 (log target)**: save it with `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)` so that `predict()` returns L/100 km directly; the app never applies `exp` itself.
- If the main model is **M5**: the interaction terms live inside the pipeline, and the app passes only the original features.

Features are passed to the model through `src/features.py` and `get_feature_lists()` exactly as at training time; do not re-implement that logic. If the hybrid-filtering rule changes (see open question 1 in [decisions.md](decisions.md)), the vehicle list updates itself because the app reads `fuel_clean.csv`.

## 6. Priorities and effort

| Priority | Part | Hours |
|---|---|---|
| Required | Vehicle selector (3.1, 3.2), Adjust specifications (3.3), comparison sentence | 5 |
| Required | Chart ① (4.1) | 2 |
| Required | Chart ② (4.2) | 3 |
| Required | Error line and Model information (4.4) | 1 |
| Optional | Vehicle-group tab (4.3) | 1 |
| Optional | Dashed lines outside the data range in chart ② | 1 |

The required part takes about **11 hours**. Finish it, test it, and only then work on the optional parts. Packaging (`requirements.txt` and a test on a clean machine) takes about 2 more hours.

## 7. Acceptance checks

- Any two vehicles: a prediction, the comparison sentence and both charts appear, with no errors.
- A model with a single year or variant: the Year and Variant inputs are auto-selected, with no errors.
- Adjusting a specification: the label changes to "Custom vehicle" and the measured marker disappears.
- The markers of A and B in chart ② lie on their lines and equal the predictions in chart ①.
- The MAE shown in the app matches `results/comparison.csv`.
- `streamlit run app/app.py` works on a clean machine after installing `requirements.txt`.

## 8. Out of scope

- Cumulative fuel use over the years, fuel cost, vehicle price.
- Predictions for future calendar years: `model_year` has almost no effect (p = 0.75) and the data only covers 2021–2025.
- Free-form entry of a vehicle that is not in the list (use "Adjust specifications" on a similar vehicle instead).
- Hybrid and electric vehicles.
