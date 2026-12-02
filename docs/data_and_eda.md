# Data Summary and EDA Findings

Figures come from the code as run (`results/cleaning_log.csv`, `notebooks/02_eda.ipynb`). Plots are in `results/figures/`. Decision IDs (D…, N…) refer to [decisions.md](decisions.md); data provenance is in [`data/DATA_SOURCE.md`](../data/DATA_SOURCE.md).

The coefficients and R² values below come from exploratory regressions on the full dataset, not from the final models.

## 1. Data summary

### 1.1 Cleaning pipeline

| Step | ID | Rows before | Rows after | Dropped |
|---|---|---:|---:|---:|
| Read and merge 2021–2025 | D1, D2, N2, N3 | – | 4,355 | – |
| 1. Drop blank / footnote rows | – | 4,355 | 4,355 | 0 |
| 2. Coerce numeric types, drop rows missing the target | – | 4,355 | 4,355 | 0 |
| 3. Missing feature values | D11 | 4,355 | 4,355 | 0 |
| 4. Remove fully duplicated rows | D5 | 4,355 | 4,355 | 0 |
| 5. Drop hybrid vehicles | D3, N9 | 4,355 | 4,228 | 127 |
| 6. Filter fuel types E / N (E = 1.25% → kept) | D4 | 4,228 | 4,228 | 0 |
| 7. Parse transmission, group vehicle class | D9, D10, N4, N8 | 4,228 | 4,228 | 0 |
| 8. Drop six leakage columns | – | 4,228 | 4,228 | 0 |

Output: `data/processed/fuel_clean.csv`, 4,228 rows and 13 columns. `split()` produces 3,382 training and 846 test rows.

### 1.2 Features

| Feature | Type | Distinct values | Values |
|---|---|---:|---|
| `engine_size_l` | float | 40 | 1.0–8.0 L |
| `cylinders` | integer | 8 | 3, 4, 5, 6, 8, 10, 12, 16 |
| `gears` | integer | 8 | 0, 1, 5–10 (0 = AV with no gear count) |
| `model_year` | integer | 5 | 2021–2025 |
| `fuel_type` | categorical | 4 | X (1,808), Z (2,259), D (108), E (53) |
| `trans_type` | categorical | 5 | AS (1,729), A (1,167), AM (569), AV (394), M (369) |
| `vehicle_group` | categorical | 7 | small_car (1,134), suv_small (932), large_car (727), suv_standard (710), pickup (541), wagon (115), van (69) |
| `is_cvt` | binary | 2 | 1 in 394 rows |

`make`, `model`, `vehicle_class` and `transmission` stay in the file for lookup but are not model inputs.

### 1.3 Target `comb_l100` (L/100 km)

| Min | Max | Mean | Median | Skewness | Skewness after log |
|---:|---:|---:|---:|---:|---:|
| 4.0 | 26.1 | 11.22 | 11.0 | 0.749 | −0.158 |

## 2. Key EDA findings

- **Engine size is strongly related to consumption.** r = 0.806; a single-variable fit gives an exploratory R² of 0.650 (`02_engine_vs_target.png`). `cylinders` correlates almost as strongly (0.81), and the median rises at every cylinder count, from 7.8 (3 cylinders) to 26.1 (16). Only 2 vehicles have 5 cylinders and 10 have 16 (`03_cyl_vs_target.png`).
- **Multicollinearity.** r(`engine_size_l`, `cylinders`) = 0.918; VIF is 6.43 and 6.36 respectively, against 1.10 for `gears` and 1.00 for `model_year` (`08_engine_vs_cyl.png`, `09_corr_heatmap.png`).
- **Vehicle groups differ clearly.** Medians range from 9.1 (`wagon`) to 13.0 (`suv_standard`), a gap of 3.9 L/100 km (`04_class_vs_target.png`).
- **The engine-size slope differs between groups.** From 1.17 (`pickup`) to 1.94 (`small_car`) L/100 km per litre. `van` is 1.01 but its 95% confidence interval is wide (0.19–1.84) (`10_engine_by_class.png`).
- **Fuel type shifts the level.** At the same engine size, the mean residual around the common line is X −0.40, Z +0.26, D −0.75, E +4.10 (`02_engine_vs_target.png`); the raw median for E is 18.1 (`05_fuel_vs_target.png`). D only occurs at 2.8–3.0 L.
- **The target is right-skewed and a log transform reduces it.** Skewness goes from 0.749 to −0.158 (`01_target_hist.png`).
- **Little curvature in a single variable.** Adding `engine_size_l²` changes R² from 0.6498 to 0.6560 (+0.0062); the quadratic coefficient is −0.109 (`02_eda.ipynb`, section 12.2).
- **Transmission and year.** The AV median is 7.7 against 10.9–11.9 for other types, and the number of gears shows no steady trend (`06_trans_vs_target.png`). The yearly mean varies only between 11.09 and 11.32; the exploratory coefficient is −0.010 per year with p = 0.75 (`07_year_trend.png`).
