# 1. Problem and motivation

## 1.1 Motivation

Car buyers usually choose a **segment** first (small car, small SUV, pickup, …), because the segment reflects their needs and budget. They are then often undecided between several models or trims **within that segment**. These vehicles look alike but differ in their specifications: engine size, number of cylinders, transmission type and fuel type. The question is: *how much do those differences change fuel consumption?*

The data shows that this question is worth answering:

- **Consumption varies widely within a segment.** In the `suv_small` group, 80% of vehicles lie between 8.0 and 12.2 L/100 km (10th to 90th percentile). In the `small_car` group the range is 7.7–14.5 L/100 km.
- **Knowing the segment is not enough.** Vehicle group alone explains only about 21% of the variance in consumption (exploratory R² = 0.21). The rest depends on the technical specifications.
- **Official ratings exist only for tested configurations.** To answer "what if I chose the smaller engine or a different transmission?", a buyer needs a model that estimates consumption from the specifications.

We therefore use **Linear Regression**. Beyond prediction, the coefficients of a linear model can be read directly: *one extra litre of engine size, or switching to a CVT, adds or saves this many L/100 km*. This is exactly what a buyer needs to compare two vehicles. The application in section 6 is built on this idea: the user selects two vehicles A and B, sees the predicted consumption of each, and sees in the charts which specifications cause the difference.

## 1.2 Problem statement

| Item | Description |
|---|---|
| Task | Supervised regression (continuous target) |
| Target | `comb_l100` – combined (city + highway) fuel consumption, in **L/100 km** |
| Model | Linear Regression (OLS); five models M1–M5, each testing one hypothesis from the EDA (section 3) |
| Inputs | 7 technical specifications known **before** a vehicle is tested (table below) |

| Feature | Type | Values |
|---|---|---|
| `engine_size_l` | numeric | Engine displacement, 1.0–8.0 L |
| `cylinders` | numeric | Number of cylinders: 3, 4, 5, 6, 8, 10, 12, 16 |
| `gears` | numeric | Number of gears: 0, 1, 5–10 (0 = CVT with no gear count) |
| `model_year` | numeric | Model year, 2021–2025 |
| `fuel_type` | categorical | X regular gasoline, Z premium gasoline, D diesel, E E85 |
| `trans_type` | categorical | A automatic, AS automatic with select shift, AM automated manual, AV continuously variable (CVT), M manual |
| `vehicle_group` | categorical | 7 segments: small_car, large_car, wagon, suv_small, suv_standard, pickup, van |

**Scope.** Values are measured under Canada's standard test procedure and do not reflect real-world driving. The model is meant for **relative comparison** between vehicles, not for predicting exactly how much fuel a particular driver will use.

# 2. Data description

## 2.1 Source

| | |
|---|---|
| Dataset | Fuel Consumption Ratings |
| Publisher | Natural Resources Canada (NRCan), Government of Canada |
| Dataset page | <https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64> |
| Licence | Open Government Licence – Canada |
| Scope used | Model years 2021–2025 |

| File | Encoding | Rows | Rows kept |
|---|---|---:|---:|
| `my2015-2024-fuel-consumption-ratings.csv` | UTF-8 | 10,060 | 3,654 (years 2021–2024) |
| `my2025-fuel-consumption-ratings.csv` | CP1252 | 701 | 701 |
| **Merged** | | | **4,355 rows × 15 columns** |

We keep only the five most recent model years so that the data reflects vehicles currently on sale. The two files use different text encodings and spell vehicle names inconsistently (for example "Coupé" and "Coup "). The loader therefore detects the encoding of each file and normalises model names, so that the same vehicle is spelled identically in every year.

## 2.2 Variables

Each of the 15 raw columns plays one of four roles:

| Role | Columns | Notes |
|---|---|---|
| **Target** | `comb_l100` | L/100 km |
| **Features used directly** | `model_year`, `engine_size_l`, `cylinders`, `fuel_type` | |
| **Source of derived features / lookup** | `transmission`, `vehicle_class`, `make`, `model` | Not model inputs; used by the app to find vehicles |
| **Target leakage – dropped** | `city_l100`, `hwy_l100`, `comb_mpg`, `co2_gkm`, `co2_rating`, `smog_rating` | Measured in the same test as the target, or computed from it |

Three features are derived from text columns:

- **`trans_type` and `gears`** are split from the transmission code. For example, `AS8` gives type `AS` and 8 gears. CVTs with no gear count get `gears = 0` (149 vehicles).
- **`vehicle_group`** merges NRCan's 15 detailed vehicle classes into 7 segments, so that each group has enough vehicles to estimate a coefficient:

| Segment | Original classes | Vehicles |
|---|---|---:|
| small_car | two-seater, minicompact, subcompact, compact | 1,134 |
| large_car | mid-size, full-size | 727 |
| wagon | station wagon: small, mid-size | 115 |
| suv_small | SUV: small | 932 |
| suv_standard | SUV: standard | 710 |
| pickup | pickup truck: small, standard | 541 |
| van | minivan, van: passenger, special purpose vehicle | 69 |

## 2.3 Preprocessing

All preprocessing is done by one shared function, so every model receives exactly the same dataset. The number of rows after each step is recorded below.

| Step | Rows after step | Removed |
|---|---:|---:|
| Read and merge model years 2021–2025 | 4,355 | – |
| 1–2. Drop blank/footnote rows; convert numeric columns; drop rows missing the target | 4,355 | 0 |
| 3. Handle missing feature values | 4,355 | 0 |
| 4. Drop fully duplicated rows | 4,355 | 0 |
| 5. **Drop hybrid vehicles** (name contains "Hybrid" or "HEV") | 4,228 | **127** |
| 6. Drop fuel types with fewer than 1% of rows | 4,228 | 0 |
| 7. Split transmission codes, group vehicle classes | 4,228 | 0 |
| 8. **Drop the 6 leakage columns** | 4,228 | 0 (13 columns left) |

The cleaned dataset has **4,228 rows × 13 columns**. Key points:

- **The raw data is clean.** There are no missing values in the features or the target, no exact duplicates and no invalid transmission codes. The only step that removes rows is the hybrid filter.
- **Hybrids are removed.** Their consumption depends on an electric drivetrain that none of our features describe. Keeping them would add large errors that the models cannot explain.
- **E85 is kept.** E85 has 53 vehicles, 1.25% of the rows, above the 1% threshold. No vehicle uses natural gas (N).
- **Outliers are kept.** 36 rows (0.85%) have a standardised residual beyond ±3 in the exploratory regression. They are reported but not removed, since they are real vehicles.
- **Leakage columns are dropped.** This is the most important step. Keeping city/highway consumption or CO₂ would let the model "predict consumption from consumption" and give an artificially high R². These columns are also unavailable for an untested configuration.

**Encoding and split.**

- Numeric features are used as-is.
- Categorical features are one-hot encoded inside each model's pipeline, dropping one reference level to avoid perfect collinearity with the intercept. Reference levels: `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`. A separate CVT indicator was not used, because it duplicates `trans_type = AV` exactly.
- All models share **one** 80/20 split (`random_state = 42`): **3,382 training / 846 test rows**.
- 5-fold cross-validation is run on the training set only.

## 2.4 Exploratory data analysis

Target `comb_l100` after cleaning: min 4.0, max 26.1, mean 11.22, median 11.0 L/100 km. Coefficients and R² values in this section come from exploratory regressions on the full dataset, not from the final models.

![Distribution of comb_l100](../../results/figures/01_target_hist.png)

*Figure 2.1. Distribution of `comb_l100`.* The distribution is right-skewed (skewness 0.749) because of a tail of high-consumption vehicles. A log transform almost removes the skew (−0.158). **→ Basis for M4 (log target).**

![Engine size vs comb_l100](../../results/figures/02_engine_vs_target.png)

*Figure 2.2. `engine_size_l` vs. `comb_l100`, one panel per fuel type (grey = all data).* Engine size is the strongest single predictor: r = 0.806, and a straight line explains about 65% of the variance. Adding a squared term raises R² by only 0.0062, so the relationship is close to linear. At the same engine size, E85 vehicles sit on average +4.10 L/100 km above the common line and diesel vehicles −0.75 below it. **→ Basis for M1 (engine size only) and for adding `fuel_type` in M2.**

![Cylinders vs comb_l100](../../results/figures/03_cyl_vs_target.png)

*Figure 2.3. `comb_l100` by number of cylinders.* The median rises at every level, from 7.8 (3 cylinders) to 26.1 (16 cylinders), with r ≈ 0.81. Some levels have very few vehicles (5 cylinders: 2; 16 cylinders: 10), so estimates at the extremes are uncertain.

![Vehicle group vs comb_l100](../../results/figures/04_class_vs_target.png)

*Figure 2.4. `comb_l100` by `vehicle_group`.* Medians differ by 3.9 L/100 km between `wagon` (9.1) and `suv_standard` (13.0). The boxes overlap heavily, however: the spread **within** a segment is larger than the gap **between** segments, which matches the motivation in section 1.1. **→ Basis for adding `vehicle_group` in M2.**

![Fuel type vs comb_l100](../../results/figures/05_fuel_vs_target.png)

*Figure 2.5. `comb_l100` by `fuel_type`.* Regular (1,808) and premium gasoline (2,259) make up almost all vehicles. Diesel (108) and E85 (53) are rare, and diesel only occurs with 2.8–3.0 L engines. The effect of fuel type is therefore better judged from the residuals at the same engine size (Figure 2.2) than from the raw medians.

![Transmission vs comb_l100](../../results/figures/06_trans_vs_target.png)

*Figure 2.6. `comb_l100` by `trans_type` and number of gears.* CVTs (AV) have a clearly lower median (7.7) than the other types (10.9–11.9). The number of gears shows no steady trend, and the 0- and 1-gear values all belong to AV. **→ The coefficients of `gears` and AV must be read together.**

![Model year trend](../../results/figures/07_year_trend.png)

*Figure 2.7. Mean `comb_l100` by model year.* The line is almost flat (11.09–11.32). The exploratory slope is −0.010 L/100 km per year and not statistically significant (p = 0.75). `model_year` is kept for consistency across models.

![Engine size vs cylinders](../../results/figures/08_engine_vs_cyl.png)

*Figure 2.8. `engine_size_l` vs. `cylinders`.* The two variables are very strongly correlated (r = 0.918; VIF 6.43 and 6.36). **→ Basis for M3 (dropping `cylinders`).**

![Correlation heatmap](../../results/figures/09_corr_heatmap.png)

*Figure 2.9. Correlation matrix of the numeric variables.* Multicollinearity is confined to the engine size–cylinders pair. `gears` and `model_year` are nearly independent of the other features (VIF 1.10 and 1.00).

![Engine-size slope by vehicle group](../../results/figures/10_engine_by_class.png)

*Figure 2.10. `engine_size_l` vs. `comb_l100` by segment; the last panel shows each slope with its 95% confidence interval.* One extra litre adds 1.94 L/100 km for `small_car` but only 1.17 for `pickup`. The `van` slope (1.01) is very uncertain (95% CI 0.19–1.84; only 69 vehicles). **→ Basis for M5 (engine size × segment interaction).**

**EDA summary → model design.**

| Finding | Model |
|---|---|
| Engine size is the strongest predictor and close to linear (Figure 2.2) | M1 |
| Segment, fuel type and transmission each shift consumption (Figures 2.2, 2.4, 2.6) | M2 |
| Engine size and cylinders are collinear (Figure 2.8) | M3 |
| The target is right-skewed and a log removes the skew (Figure 2.1) | M4 |
| The engine-size slope differs between segments (Figure 2.10) | M5 |

## 2.5 Limitations of the data

- **Configurations repeated across years.** 66.7% of rows belong to configurations that appear in two or more years, and 57.7% of test rows have a near-identical twin in the training set. Test metrics may therefore be optimistic for an entirely new vehicle. Section 4 also reports GroupKFold by (make, model) to check this.
- **Few distinct feature combinations.** Ignoring `model_year`, the 4,228 rows contain only 393 distinct feature combinations. Vehicles that are identical from the model's point of view still differ in consumption, and no model built on these features can remove that error.
- **Some hybrids remain.** The filter uses the vehicle name only. 75 rows whose names suggest a hybrid (e.g. Prius, Niro) are kept and may appear as vehicles that consume much less than predicted.
- **Rare groups.** Diesel (108), E85 (53), van (69), wagon (115), 5 cylinders (2) and 16 cylinders (10) have few samples, so their coefficients are less precise.
- **Laboratory ratings.** The values do not reflect real-world consumption.
