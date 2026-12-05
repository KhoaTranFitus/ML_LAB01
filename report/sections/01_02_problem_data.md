<!--
Report sections 1–2 (task R21, owner: Thông).
Every number comes from docs/data_and_eda.md, docs/decisions.md, data/DATA_SOURCE.md or
results/cleaning_log.csv. Image paths are relative to report/sections/.
-->

# 1. Problem and motivation

## 1.1 Problem statement

- Task: **supervised regression** — predict a continuous value from vehicle specifications.
- Target: `comb_l100`, combined (city + highway) fuel consumption in **L/100 km**, as rated by NRCan.
- Model family: ordinary least squares Linear Regression; five models M1–M5 compared on one shared train/test split (D7).
- Input features (7, all known before a vehicle is tested):

| Feature | Type | Unit / values |
|---|---|---|
| `engine_size_l` | numeric | litres, 1.0–8.0 |
| `cylinders` | numeric | count: 3, 4, 5, 6, 8, 10, 12, 16 |
| `gears` | numeric | count: 0, 1, 5–10 (0 = CVT with no gear count) |
| `model_year` | numeric | 2021–2025 |
| `fuel_type` | categorical | X, Z, D, E |
| `trans_type` | categorical | A, AM, AS, AV, M |
| `vehicle_group` | categorical | small_car, large_car, wagon, suv_small, suv_standard, pickup, van |

This project predicts the combined fuel consumption of a light-duty vehicle, measured in litres per 100 km, from a small set of technical specifications that are known before the vehicle is ever tested: engine displacement, number of cylinders, number of gears, model year, fuel type, transmission type and vehicle group. Because the target is a continuous quantity, the task is a supervised regression problem. We deliberately restrict ourselves to ordinary least squares Linear Regression and compare five model specifications (M1–M5), each designed to test one hypothesis raised by the exploratory analysis, all trained and evaluated on the same train/test split so that their metrics are directly comparable.

## 1.2 Why this problem / practical value

- Buyers comparing two vehicles can estimate consumption from specifications alone (the purpose of our app, section 6).
- A prediction is possible for a configuration that has no published rating.
- Linear Regression is interpretable: each coefficient is a change in L/100 km per unit of a feature (section 5).
- Scope: values come from Canada's standard test procedure, not real-world driving (`data/DATA_SOURCE.md`).

Fuel consumption is one of the main running costs of a vehicle and one of the figures buyers look at most when comparing models. Official ratings exist only for configurations that have actually been tested, so a model that estimates consumption from specifications alone is useful whenever a buyer wants to compare variants side by side or reason about a configuration that has no published rating; this is exactly the use case of the two-vehicle comparison app described in section 6. Beyond prediction, a linear model is transparent: each coefficient states how many L/100 km are added or saved by one unit of a specification, which lets us ask which specifications matter most and by how much. The scope of these conclusions is limited to the standardised test conditions used by NRCan, which do not reflect real-world driving.

# 2. Data description

## 2.1 Source

| | |
|---|---|
| Dataset | Fuel consumption ratings |
| Publisher | Natural Resources Canada (NRCan), Government of Canada |
| Dataset page | <https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64> |
| Licence | Open Government Licence – Canada |
| Model years used | 2021–2025 (D1) |
| Downloaded / processed | Manually into `data/raw/`; processed on 2026-12-01 (D2) |

| File | Encoding | Rows in file | Rows kept |
|---|---|---:|---:|
| `my2015-2024-fuel-consumption-ratings.csv` | `utf-8` | 10,060 | 3,654 (2021: 970, 2022: 976, 2023: 919, 2024: 789) |
| `my2025-fuel-consumption-ratings.csv` | `cp1252` (N3) | 701 | 701 |
| **Merged** | | | **4,355 rows × 15 columns** |

Facts:

- Both files are the English-language versions and share the same 15 columns (D2).
- The 2025 file does contain a `Model year` column, which is used (N2).
- Model names are normalised so configurations can be matched across files: repeated whitespace collapsed, `é` → `e`, `Coup` → `Coupe`; 227 rows contain "Coupe" after merging (N3).

The data are the official Fuel Consumption Ratings published by Natural Resources Canada on the Government of Canada open data portal under the Open Government Licence – Canada. NRCan distributes the ratings as one combined file for model years 2015–2024 and a separate file for 2025. Following the team decision to work with recent vehicles only (D1), we keep model years 2021–2025: 3,654 of the 10,060 rows of the combined file and all 701 rows of the 2025 file, for 4,355 rows and 15 columns after merging. The two files are not stored with the same text encoding (UTF-8 and Windows-1252), so the loader detects the encoding of each file and normalises model names, so that the same vehicle is spelled identically in both files and can be matched across years.

## 2.2 Variables

Raw columns (15), mapped to snake_case by `COLUMN_MAP` in `src/common.py`:

| # | Raw column | Canonical name | Meaning | Unit | Role |
|---:|---|---|---|---|---|
| 1 | Model year | `model_year` | Model year of the vehicle | year | **feature** |
| 2 | Make | `make` | Manufacturer | text | lookup-only (`ID_COLS`) |
| 3 | Model | `model` | Model name | text | lookup-only (`ID_COLS`); used by the hybrid filter (D3) |
| 4 | Vehicle class | `vehicle_class` | Detailed NRCan vehicle class (15 classes) | text | lookup-only; source of `vehicle_group` |
| 5 | Engine size (L) | `engine_size_l` | Engine displacement | L | **feature** |
| 6 | Cylinders | `cylinders` | Number of cylinders | count | **feature** |
| 7 | Transmission | `transmission` | Transmission code, e.g. `AS8`, `M6`, `AV` | text | lookup-only; source of `trans_type`, `gears`, `is_cvt` |
| 8 | Fuel type | `fuel_type` | Fuel code: X regular gasoline, Z premium gasoline, D diesel, E E85 (N natural gas: 0 rows) | code | **feature** |
| 9 | City (L/100 km) | `city_l100` | City consumption | L/100 km | leakage — dropped |
| 10 | Highway (L/100 km) | `hwy_l100` | Highway consumption | L/100 km | leakage — dropped |
| 11 | Combined (L/100 km) | `comb_l100` | Combined consumption | L/100 km | **target** |
| 12 | Combined (mpg) | `comb_mpg` | Combined consumption | mpg | leakage — dropped |
| 13 | CO2 emissions (g/km) | `co2_gkm` | CO₂ emissions | g/km | leakage — dropped |
| 14 | CO2 rating | `co2_rating` | CO₂ rating | score | leakage — dropped |
| 15 | Smog rating | `smog_rating` | Smog rating | score | leakage — dropped |

Derived features (step 7 of the cleaning pipeline, `src/features.py`):

| Feature | Derived from | Rule | Distinct values | Values (rows) |
|---|---|---|---:|---|
| `trans_type` | `transmission` | letter prefix of the code (D9) | 5 | AS (1,729), A (1,167), AM (569), AV (394), M (369) |
| `gears` | `transmission` | number in the code; 0 for AV without a number (D9, N7) | 8 | 0, 1, 5–10 |
| `is_cvt` | `transmission` | 1 if `trans_type = AV` (D9) | 2 | 1 in 394 rows — **not used** with one-hot `trans_type` (N6) |
| `vehicle_group` | `vehicle_class` | 15 classes → 7 groups via mapping table (D10, N4) | 7 | small_car (1,134), suv_small (932), large_car (727), suv_standard (710), pickup (541), wagon (115), van (69) |

Other feature distributions after cleaning: `fuel_type` X (1,808), Z (2,259), D (108), E (53); `engine_size_l` 40 distinct values; `cylinders` 8 distinct values; `model_year` 5 distinct values.

Vehicle-class → group mapping:

| Group | Original classes |
|---|---|
| small_car | two-seater, minicompact, subcompact, compact |
| large_car | mid-size, full-size |
| wagon | station wagon: small, station wagon: mid-size |
| suv_small | SUV: small |
| suv_standard | SUV: standard |
| pickup | pickup truck: small, pickup truck: standard |
| van | minivan, van: passenger, special purpose vehicle |

Each of the 15 raw columns plays one of four roles. `comb_l100` is the target. Four raw columns enter the models directly (`model_year`, `engine_size_l`, `cylinders`, `fuel_type`), and three more features are derived from text columns: the transmission code such as `AS8` is split into its type (`trans_type`) and its number of gears (`gears`), and the 15 detailed vehicle classes are grouped into 7 broader `vehicle_group`s so that each category has enough vehicles to estimate a coefficient. The original columns `make`, `model`, `vehicle_class` and `transmission` are kept in the cleaned file only to identify vehicles (for example in the app) and are not model inputs. The remaining six columns — city and highway consumption, consumption in mpg, CO₂ emissions and the two ratings — are removed because they leak the target (section 2.3.3).

## 2.3 Preprocessing

### 2.3.1 Cleaning pipeline

From `results/cleaning_log.csv` (`preprocess()` in `src/common.py`):

| Step | Decision | Rows before | Rows after | Removed | Columns after |
|---|---|---:|---:|---:|---:|
| Read and merge 2021–2025 | D1, D2, N2, N3 | – | 4,355 | – | 15 |
| 1. Drop blank / footnote rows | – | 4,355 | 4,355 | 0 | 15 |
| 2. Coerce numeric types, drop rows missing the target | – | 4,355 | 4,355 | 0 | 15 |
| 3. Missing feature values | D11 | 4,355 | 4,355 | 0 | 15 |
| 4. Remove fully duplicated rows | D5 | 4,355 | 4,355 | 0 | 15 |
| 5. Drop hybrid vehicles | D3, N9 | 4,355 | 4,228 | 127 | 15 |
| 6. Filter fuel types E / N | D4 | 4,228 | 4,228 | 0 | 15 |
| 7. Parse transmission, group vehicle class | D9, D10, N4, N8 | 4,228 | 4,228 | 0 | 19 |
| 8. Drop leakage columns | – | 4,228 | 4,228 | 0 | 13 |

Output: `data/processed/fuel_clean.csv`, **4,228 rows × 13 columns**.

### 2.3.2 Decisions applied (facts per decision)

- **D3 – hybrids dropped.** Model name contains `hybrid` or `HEV` → 127 rows dropped (45 distinct make + model names); by year 2021: 16, 2022: 21, 2023: 25, 2024: 30, 2025: 35.
- **D4 – rare fuels.** Drop a fuel type if < 1% of rows (measured after D3). E: 53 rows = 1.25% → kept. N: 0 rows → nothing to drop.
- **D5 – duplicates.** Only fully identical rows are dropped: 0 found. Configurations repeated across years are kept (see 2.5).
- **D6 – outliers kept.** 36 rows (0.85%) have |standardised residual| > 3 in the exploratory engine-size regression (34 above, 2 below); reported, 0 dropped.
- **D9 – CVT encoding.** 394 AV rows: 149 with no gear count (`gears = 0`), 245 with one (AV1: 28, AV6: 39, AV7: 38, AV8: 105, AV10: 35). N7: AV1 kept as `gears = 1` (28 rows).
- **D10 / N4 – vehicle classes.** "Sport utility vehicle" renamed to "SUV" before mapping (1,642 rows: suv_small 932, suv_standard 710); all 15 classes match the main table, 0 rows use the keyword fallback.
- **D11 – missing values.** No feature has missing values; 0 rows affected. (Only `co2_rating` and `smog_rating` have gaps in older years, and both are dropped.)
- **N3 – encoding.** 2025 file read as `cp1252`; model names normalised (see 2.1).
- **N6 – `is_cvt`.** Equals `trans_type = AV` exactly; using both makes the design matrix rank-deficient (19 columns, rank 18), so models that one-hot `trans_type` do not use `is_cvt`.
- **N8 – invalid transmission codes.** Would be dropped and logged; 0 rows (every code valid).

### 2.3.3 Dropped columns and why

- **Leakage (6):** `city_l100`, `hwy_l100`, `comb_mpg`, `co2_gkm`, `co2_rating`, `smog_rating`. They come from the same test as the target or are computed from it, so they are not available for an untested vehicle. After dropping them, 0 rows are identical on the remaining columns (cleaning log, step 8).
- **Lookup-only (kept in the file, not model inputs):** `make`, `model`, `vehicle_class`, `transmission`. `split()` drops them together with the target.

### 2.3.4 Encoding and split

- Numeric features are used as-is: `engine_size_l`, `cylinders`, `gears`, `model_year`.
- Categorical features are one-hot encoded inside each model's sklearn `Pipeline` (`ColumnTransformer` + `LinearRegression`), with one reference level dropped:

| Feature | Reference level | Other levels (dummies) |
|---|---|---|
| `fuel_type` | X | Z, D, E |
| `trans_type` | A | AM, AS, AV, M |
| `vehicle_group` | small_car | large_car, wagon, suv_small, suv_standard, pickup, van |

- Train/test split: `test_size = 0.2`, `random_state = 42`, one shared split for all models → **3,382 train / 846 test** rows.
- Cross-validation: 5-fold `KFold(shuffle=True, random_state=42)` on the training set only.

Preprocessing is implemented once in `preprocess()` and shared by every model, and each of its eight steps is logged with the decision that justifies it. The raw data turned out to be clean: there are no blank rows, no missing values in any feature or in the target, no exact duplicates and no invalid transmission codes, so the only step that removes rows is the hybrid filter (D3), which drops 127 vehicles whose model name contains "Hybrid" or "HEV". Hybrids are excluded because their consumption depends on an electric drivetrain that none of our features describe; keeping them would add large errors the models cannot explain. Ethanol (E85) vehicles make up 1.25% of the remaining rows, above the 1% threshold of D4, so they are kept. The most important removal is of columns rather than rows: the six columns that are measured in the same test as the target, or computed from it, would let a model "predict" consumption from consumption itself, giving an unrealistically high R² that would be useless for an untested vehicle. Categorical features are one-hot encoded inside each model's pipeline, dropping one reference level per variable (X, A and small_car) to avoid perfect collinearity with the intercept; for the same reason `is_cvt` is never used together with `trans_type`. Finally, all models share a single 80/20 split with a fixed random seed, giving 3,382 training and 846 test rows, and cross-validation is run only on the training set.

## 2.4 Exploratory data analysis

Target summary (`comb_l100`, after cleaning):

| Min | Max | Mean | Median | Skewness | Skewness after log |
|---:|---:|---:|---:|---:|---:|
| 4.0 | 26.1 | 11.22 | 11.0 | 0.749 | −0.158 |

Note: coefficients and R² values in this section come from exploratory regressions on the full dataset, not from the final models.

### Figure 2.1 – Target distribution

![Distribution of comb_l100](../../results/figures/01_target_hist.png)

*Figure 2.1. Distribution of combined fuel consumption `comb_l100` (L/100 km).*

- Range 4.0–26.1; mean 11.22, median 11.0.
- Right-skewed: skewness 0.749 → −0.158 after log (motivates M4).

Combined consumption ranges from 4.0 to 26.1 L/100 km. Most vehicles lie close to the centre (median 11.0), but a long tail of high-consumption vehicles pulls the mean slightly above the median (11.22) and gives a skewness of 0.749. Taking the logarithm almost removes this asymmetry (skewness −0.158), which motivates testing a log-target model (M4).

### Figure 2.2 – Engine size vs. target

![Engine size vs comb_l100](../../results/figures/02_engine_vs_target.png)

*Figure 2.2. `engine_size_l` vs. `comb_l100`, one panel per fuel type (grey = all data, N12).*

- r = 0.806; single-variable exploratory R² = 0.650.
- Mean residual around the common line by fuel: X −0.40, Z +0.26, D −0.75, E +4.10.
- Adding `engine_size_l²`: R² 0.6498 → 0.6560 (+0.0062), quadratic coefficient −0.109 (`02_eda.ipynb` §12.2).

Engine size is the single strongest predictor of consumption: the correlation is 0.806 and a straight line alone explains about 65% of the variance, which is why it is the only feature of the baseline M1. The relationship is close to linear, since adding a squared term raises R² by only 0.0062. The panels show, however, that vehicles with the same engine size do not all sit on the same line: E85 vehicles lie on average 4.10 L/100 km above it and diesel vehicles 0.75 below, so fuel type shifts the level of consumption and must be included as a feature (M2).

### Figure 2.3 – Cylinders vs. target

![Cylinders vs comb_l100](../../results/figures/03_cyl_vs_target.png)

*Figure 2.3. `comb_l100` by number of cylinders.*

- Correlation with target ≈ 0.81.
- Median rises at every cylinder count: 7.8 (3 cylinders) → 26.1 (16).
- Sparse levels: only 2 vehicles with 5 cylinders, 10 with 16.

Consumption increases steadily with the number of cylinders: the median rises at every step, from 7.8 L/100 km for 3-cylinder engines to 26.1 for 16-cylinder ones, and the correlation (about 0.81) is as strong as that of engine size. Some levels are very rare, however (2 vehicles with 5 cylinders and 10 with 16), so estimates at the extremes rest on very few observations.

### Figure 2.4 – Vehicle group vs. target

![Vehicle group vs comb_l100](../../results/figures/04_class_vs_target.png)

*Figure 2.4. `comb_l100` by `vehicle_group`.*

- Medians from 9.1 (`wagon`) to 13.0 (`suv_standard`): gap of 3.9 L/100 km.

The seven vehicle groups differ clearly in consumption. Wagons have the lowest median (9.1 L/100 km) and standard SUVs the highest (13.0), a gap of 3.9 L/100 km. Since this difference is large compared with the overall spread of the target, vehicle group is included as a categorical feature in M2–M5.

### Figure 2.5 – Fuel type vs. target

![Fuel type vs comb_l100](../../results/figures/05_fuel_vs_target.png)

*Figure 2.5. `comb_l100` by `fuel_type`.*

- Raw median for E is 18.1.
- Counts: X 1,808, Z 2,259, D 108, E 53.
- D occurs only at 2.8–3.0 L engines.

Regular (X) and premium (Z) gasoline account for almost all vehicles, while diesel (108) and E85 (53) are rare. E85 vehicles stand out with a median of 18.1 L/100 km. Part of the raw differences between fuel types reflects which engines use them — diesel only appears with 2.8–3.0 L engines — so the residuals in Figure 2.2, which compare vehicles at the same engine size, are a better guide to the effect of fuel type than the raw medians.

### Figure 2.6 – Transmission vs. target

![Transmission vs comb_l100](../../results/figures/06_trans_vs_target.png)

*Figure 2.6. `comb_l100` by `trans_type` and number of gears.*

- AV median 7.7 vs. 10.9–11.9 for the other types.
- Number of gears shows no steady trend.

Continuously variable transmissions (AV) have a clearly lower median consumption (7.7 L/100 km) than all other types (10.9–11.9). The number of gears, in contrast, shows no steady trend; the lowest values at 0 and 1 gears are AV vehicles, so the effects of `gears` and of the AV category overlap and their coefficients should be read together.

### Figure 2.7 – Model year trend

![Yearly trend of comb_l100](../../results/figures/07_year_trend.png)

*Figure 2.7. Mean `comb_l100` by `model_year`.*

- Yearly mean only varies between 11.09 and 11.32.
- Exploratory coefficient −0.010 per year, p = 0.75.

Average consumption is almost flat over the five model years, moving only between 11.09 and 11.32 L/100 km. The exploratory slope of −0.010 L/100 km per year is not statistically significant (p = 0.75), so model year is not expected to contribute much on its own; it is kept as a feature for consistency across models.

### Figure 2.8 – Engine size vs. cylinders

![Engine size vs cylinders](../../results/figures/08_engine_vs_cyl.png)

*Figure 2.8. `engine_size_l` vs. `cylinders`.*

- r(`engine_size_l`, `cylinders`) = 0.918 → multicollinearity.
- VIF 6.43 (`engine_size_l`) and 6.36 (`cylinders`).

Engine size and number of cylinders are strongly related (r = 0.918): larger engines almost always have more cylinders. With VIF values of 6.43 and 6.36, the two coefficients will be hard to separate when both are in the model, so M3 removes `cylinders` to check whether it adds any information once engine size is known.

### Figure 2.9 – Correlation heatmap

![Correlation heatmap](../../results/figures/09_corr_heatmap.png)

*Figure 2.9. Correlation matrix of the numeric features and the target.*

- engine_size_l–target 0.806; cylinders–target ≈ 0.81; engine_size_l–cylinders 0.918.
- VIF: `gears` 1.10, `model_year` 1.00 (vs. 6.43 / 6.36 above).

The heatmap summarises the numeric relationships: engine size and cylinders are both strongly correlated with the target and with each other, whereas `gears` and `model_year` are almost independent of the other features (VIF 1.10 and 1.00). Multicollinearity is therefore confined to the engine-size/cylinders pair.

### Figure 2.10 – Engine-size slope by vehicle group

![Engine size vs comb_l100 by vehicle group](../../results/figures/10_engine_by_class.png)

*Figure 2.10. `engine_size_l` vs. `comb_l100`, one panel per `vehicle_group` (grey = all data); last panel: slope per group with 95% CI (N12).*

- Slope from 1.17 (`pickup`) to 1.94 (`small_car`) L/100 km per litre.
- `van`: 1.01, but wide 95% CI (0.19–1.84); only 69 van rows.

Fitting a separate line in each vehicle group shows that the effect of engine size is not the same everywhere: one extra litre adds 1.94 L/100 km for small cars but only 1.17 for pickups. The van slope (1.01) is very uncertain, with a 95% confidence interval from 0.19 to 1.84, because there are only 69 vans. These differences motivate M5, which adds an engine size × vehicle group interaction.

**EDA summary.** Engine size is the dominant predictor and is roughly linear, which justifies the single-variable baseline M1. Vehicle group, fuel type and transmission type each shift the level of consumption, so all specifications are combined in M2. The strong correlation between engine size and cylinders motivates M3, the right skew of the target motivates the log model M4, and the different engine-size slopes across vehicle groups motivate the interaction model M5.

## 2.5 Limitations of the data

- **Configurations repeated across years (D5, open question 2).**
  - 1,061 configurations appear in ≥ 2 years, covering 2,820 of 4,228 rows (66.7%); all kept.
  - 57.7% of test rows share make, model, specification and target with a training row; 33.5% match a training row on every feature (incl. year) and the target.
  - → test metrics are likely optimistic for entirely new vehicles.
- **Few distinct feature combinations (open question 3).** Without `model_year`, the 4,228 rows contain only 393 distinct feature combinations.
- **Suspected hybrids kept (N9).** D3 only matches "Hybrid"/"HEV" in the name; 75 rows have suspicious names (Prius, Niro, Insight, Venza, Sienna, Lexus …h/…h+) and 70 rows have city ≤ highway consumption (sets may overlap). Not removed; the city ≤ highway signal is not conclusive.
- **Rare categories.** D: 108 rows, only at 2.8–3.0 L; E: 53 rows (1.25%); 5 cylinders: 2 vehicles; 16 cylinders: 10; van: 69 rows; wagon: 115 rows.
- **Outliers kept (D6).** 36 rows (0.85%) with |standardised residual| > 3.
- **Laboratory ratings.** Values come from Canada's standard test procedure and do not reflect real-world consumption.

Several properties of the data limit how far the results can be generalised. Manufacturers often carry the same configuration over several model years, and two thirds of the rows belong to such repeated configurations; as a result, 57.7% of test rows have an almost identical twin in the training set, so the test metrics probably overstate how well the models would predict a genuinely new vehicle. The 4,228 rows also contain only 393 distinct feature combinations once the model year is ignored, meaning that vehicles which look identical to the model can still differ in consumption, an error no model built on these features can remove. The hybrid filter relies on the model name only, so some hybrids are probably still in the data and may appear as vehicles that consume much less than predicted. Finally, several categories are small (diesel, E85, vans, 5- and 16-cylinder engines), so their coefficients are estimated with low precision, and all figures describe laboratory test conditions rather than real-world driving.
