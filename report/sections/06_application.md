# 6. Application

## 6.1 Overview

Fuel Consumption Comparison is a Streamlit app that compares the combined fuel consumption of vehicles A and B in L/100 km using the main model (M5). The app retrieves catalogue specifications, passes them to the model with any edits, and displays predictions alongside available measurements.

## 6.2 Features

**Vehicle selection.** Cascading **Make**, **Model** and **Year** selectors default to Toyota Corolla for A and Ford F-150 4X4 for B. Each model defaults to its latest available year, and **Year** is disabled when only one year is available.

Among the variants available in the selected year, the app defaults to the one that appears in the most distinct model years for that make and model. Ties are broken in ascending order by engine size, cylinder count, `transmission` code, `fuel_type` code and `vehicle_class`. When multiple variants are available, the caption reads “This model has N variants. Using … Change it under Adjust specifications.”

**Adjust specifications.** This expander contains **Variant** when there is more than one option, followed by **Engine size (L)**, **Cylinders**, **Transmission type**, **Gears**, **Fuel** and **Vehicle group**. If any of the six specifications differs from the selected variant, the label becomes “Custom vehicle (based on …)” and the measured value is hidden. For custom vehicles, the app warns when no catalogue vehicle has the chosen cylinder count, when the engine size falls outside the observed range for the cylinder count or when the transmission type and gear count never occur together in the catalogue. Each warning ends with “The prediction is an extrapolation.”

**① Comparison by vehicle.** The **Vehicle A** and **Vehicle B** tiles show predictions, with B also showing its signed difference from A. The comparison sentence gives the absolute difference, direction and signed percentage relative to A, or reports equal consumption if the difference rounds to zero. Coloured bars show predictions and ◆ marks available measurements for A and B. Grey bars show measurements for up to three other models per side in the same `vehicle_group`, chosen by closest `engine_size_l` using each model’s latest-year default variant. Shared comparison models appear once.

![Default comparison of Toyota Corolla and Ford F-150 4X4](../figures/06_app_overview.png)

*Figure 6.1. Default comparison.* The Corolla is predicted at 6.5 L/100 km and the F-150 4X4 at 12.6 L/100 km, so B uses 6.1 L/100 km more than A (+93%). The selectors flank the results, with the trend chart on the By engine size tab.

![Custom Vehicle B with an extrapolation warning](../figures/06_custom_warning.png)

*Figure 6.2. Custom vehicle warning.* Vehicle B is set to 8.0 L and 6 cylinders. Its bar has no ◆ marker, and the app displays “6-cylinder engines in the data range from 2.7 to 4.3 L. The prediction is an extrapolation.”

**② Trend by engine size.** The **By engine size** tab varies `engine_size_l` for each vehicle with the other specifications fixed. The line is solid within the observed minimum and maximum for the same cylinder count, with a dot if there is only one size, and dashed where the model extrapolates. Markers identify the current selections. The **How to read this chart** expander explains the slopes, the vertical gap between lines and the horizontal gap between markers. The **By vehicle group** tab changes only `vehicle_group` in Vehicle A’s effective specifications and highlights the bar for A’s current group.

Below the chart, the app displays “Mean model error: ±0.90 L/100 km”. The **Model information** expander shows the selected model name and its evaluation metrics.

![By vehicle group tab and expanded Model information](../figures/06_group_tab_model_info.png)

*Figure 6.3. Predictions by vehicle group.* The highlighted bar identifies Vehicle A’s group, and the expanded Model information panel shows the model’s evaluation metrics.

## 6.3 Inputs and outputs

| Widget or output | Type | Domain or format |
|---|---|---|
| Make, Model, Year | Select boxes | Catalogue makes, models for the selected make and years for the selected model |
| Variant | Select box | Available variants for the selected make, model and year |
| Engine size (L) | Slider | 1.0–8.0 L in 0.1 L steps |
| Cylinders, Gears | Integer select boxes | Counts observed in the catalogue |
| Transmission type, Fuel, Vehicle group | Categorical select boxes | Five transmission types, four fuels and seven vehicle groups |
| Consumption and delta | Numeric displays | `.1f` L/100 km for consumption, `+.1f` L/100 km for B’s delta |
| Relative difference | Comparison sentence | Signed whole percentage, e.g. `+93%`, when A’s prediction is nonzero and the difference rounds to a nonzero value |

## 6.4 Model integration

M5 is a fitted scikit-learn `Pipeline` with an engine size × vehicle group interaction. The app adds the repository root to `sys.path` so `joblib` can resolve `EngineGroupInteraction` from `src/model_pipelines.py` when loading `models/best_model.pkl` through `st.cache_resource`. The seven inputs are `engine_size_l`, `cylinders`, `gears`, `model_year`, `fuel_type`, `trans_type` and `vehicle_group`. The pipeline predicts `comb_l100` in L/100 km.

The app reads the row with `selected=True` in `results/comparison.csv` at runtime. The displayed test metrics are MAE 0.90 L/100 km, RMSE 1.19 L/100 km and R² 0.816. GroupKFold RMSE is 1.26 ± 0.06 L/100 km. The requirement `scikit-learn>=1.9.1,<1.10` keeps clean installs on the same minor version as the pickle, which was saved with scikit-learn 1.9.1.

From the repository root, run `pip install -r requirements.txt` followed by `streamlit run app/app.py`.

## 6.5 Limitations

A solid segment can pass through engine sizes absent from the catalogue because it spans the observed minimum and maximum for the cylinder count. The **By vehicle group** tab can extrapolate because it does not check whether the resulting combination exists. Custom vehicles have no displayed measured value for direct comparison. Near-identical names such as Giulia and Giulia AWD are separate models, so one can appear as a grey comparison bar when the other is selected.
