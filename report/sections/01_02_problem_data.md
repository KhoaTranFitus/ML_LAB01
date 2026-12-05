<!--
Skeleton for report sections 1–2 (task R21, owner: Thông).
Headings, tables, figures, numbers and bullet facts only. Every number comes from
docs/data_and_eda.md, docs/decisions.md, data/DATA_SOURCE.md or results/cleaning_log.csv.
Replace each "TODO (Thông)" marker with your own prose, then delete the bullet prompts
you have covered. Image paths are relative to report/sections/.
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

> **TODO (Thông): write paragraph** — state the problem in your own words: what is predicted, from what, and why it is a regression task.

## 1.2 Why this problem / practical value

Bullet prompts (choose, expand in your own words; drop what you don't use):

- Who would use a prediction of L/100 km from specs alone? (e.g. buyers comparing two vehicles → our app, section 6)
- Estimating consumption for a configuration that has no published rating.
- Which specifications matter most for consumption, and by how much (answered by the coefficients in section 5).
- Linear Regression is interpretable: each coefficient is a change in L/100 km per unit of a feature.
- Scope reminder: values come from Canada's standard test procedure, not real-world driving (`data/DATA_SOURCE.md`).

> **TODO (Thông): write paragraph** — motivation and practical value.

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

> **TODO (Thông): write paragraph** — describe the source and why these years/files.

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

Vehicle-class → group mapping (for reference; you may move it to an appendix):

| Group | Original classes |
|---|---|
| small_car | two-seater, minicompact, subcompact, compact |
| large_car | mid-size, full-size |
| wagon | station wagon: small, station wagon: mid-size |
| suv_small | SUV: small |
| suv_standard | SUV: standard |
| pickup | pickup truck: small, pickup truck: standard |
| van | minivan, van: passenger, special purpose vehicle |

> **TODO (Thông): write paragraph** — explain the variables and the role split (feature / target / leakage / lookup).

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

- **Leakage (6):** `city_l100`, `hwy_l100`, `comb_mpg`, `co2_gkm`, `co2_rating`, `smog_rating`.
  - Prompt: each is measured from the same test as the target, or computed from it (combined = city + highway mix; mpg is a unit conversion; CO₂ and its ratings follow from fuel burned) — so they would not be available for an untested vehicle and would inflate R².
  - After dropping them, 0 rows are identical on the remaining columns (cleaning log, step 8).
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

> **TODO (Thông): write paragraph** — summarise preprocessing and justify the key choices (hybrids, leakage, encoding, reference levels).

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

> **TODO (Thông): write commentary.**

### Figure 2.2 – Engine size vs. target

![Engine size vs comb_l100](../../results/figures/02_engine_vs_target.png)

*Figure 2.2. `engine_size_l` vs. `comb_l100`, one panel per fuel type (grey = all data, N12).*

- r = 0.806; single-variable exploratory R² = 0.650.
- Mean residual around the common line by fuel: X −0.40, Z +0.26, D −0.75, E +4.10.
- Adding `engine_size_l²`: R² 0.6498 → 0.6560 (+0.0062), quadratic coefficient −0.109 (`02_eda.ipynb` §12.2).

> **TODO (Thông): write commentary.**

### Figure 2.3 – Cylinders vs. target

![Cylinders vs comb_l100](../../results/figures/03_cyl_vs_target.png)

*Figure 2.3. `comb_l100` by number of cylinders.*

- Correlation with target ≈ 0.81.
- Median rises at every cylinder count: 7.8 (3 cylinders) → 26.1 (16).
- Sparse levels: only 2 vehicles with 5 cylinders, 10 with 16.

> **TODO (Thông): write commentary.**

### Figure 2.4 – Vehicle group vs. target

![Vehicle group vs comb_l100](../../results/figures/04_class_vs_target.png)

*Figure 2.4. `comb_l100` by `vehicle_group`.*

- Medians from 9.1 (`wagon`) to 13.0 (`suv_standard`): gap of 3.9 L/100 km.

> **TODO (Thông): write commentary.**

### Figure 2.5 – Fuel type vs. target

![Fuel type vs comb_l100](../../results/figures/05_fuel_vs_target.png)

*Figure 2.5. `comb_l100` by `fuel_type`.*

- Raw median for E is 18.1.
- Counts: X 1,808, Z 2,259, D 108, E 53.
- D occurs only at 2.8–3.0 L engines.

> **TODO (Thông): write commentary.**

### Figure 2.6 – Transmission vs. target

![Transmission vs comb_l100](../../results/figures/06_trans_vs_target.png)

*Figure 2.6. `comb_l100` by `trans_type` and number of gears.*

- AV median 7.7 vs. 10.9–11.9 for the other types.
- Number of gears shows no steady trend.

> **TODO (Thông): write commentary.**

### Figure 2.7 – Model year trend

![Yearly trend of comb_l100](../../results/figures/07_year_trend.png)

*Figure 2.7. Mean `comb_l100` by `model_year`.*

- Yearly mean only varies between 11.09 and 11.32.
- Exploratory coefficient −0.010 per year, p = 0.75.

> **TODO (Thông): write commentary.**

### Figure 2.8 – Engine size vs. cylinders

![Engine size vs cylinders](../../results/figures/08_engine_vs_cyl.png)

*Figure 2.8. `engine_size_l` vs. `cylinders`.*

- r(`engine_size_l`, `cylinders`) = 0.918 → multicollinearity.
- VIF 6.43 (`engine_size_l`) and 6.36 (`cylinders`).

> **TODO (Thông): write commentary.**

### Figure 2.9 – Correlation heatmap

![Correlation heatmap](../../results/figures/09_corr_heatmap.png)

*Figure 2.9. Correlation matrix of the numeric features and the target.*

- engine_size_l–target 0.806; cylinders–target ≈ 0.81; engine_size_l–cylinders 0.918.
- VIF: `gears` 1.10, `model_year` 1.00 (vs. 6.43 / 6.36 above).

> **TODO (Thông): write commentary.**

### Figure 2.10 – Engine-size slope by vehicle group

![Engine size vs comb_l100 by vehicle group](../../results/figures/10_engine_by_class.png)

*Figure 2.10. `engine_size_l` vs. `comb_l100`, one panel per `vehicle_group` (grey = all data); last panel: slope per group with 95% CI (N12).*

- Slope from 1.17 (`pickup`) to 1.94 (`small_car`) L/100 km per litre.
- `van`: 1.01, but wide 95% CI (0.19–1.84); only 69 van rows.

> **TODO (Thông): write commentary.**

> **TODO (Thông): write paragraph** — short EDA summary linking the findings to the model designs in section 3.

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

> **TODO (Thông): write paragraph** — discuss how these limitations affect the interpretation of the results.
