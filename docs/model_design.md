# Model Design

Five Linear Regression (OLS) models, M1–M5 (decision D7). All of them use the shared `load_raw()`, `preprocess()`, `split()` and `evaluate()` from `src/common.py`, so results are directly comparable. Evidence for each design is in [data_and_eda.md](data_and_eda.md); decision IDs are in [decisions.md](decisions.md).

## 1. Shared conventions

- One-hot encoding lives inside each model's pipeline and drops one reference level. Reference levels: `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`.
- Never use `is_cvt` together with the one-hot `trans_type` (N6).
- Cross-validation: `KFold(n_splits=5, shuffle=True, random_state=42)` on the training set for every model.
- Column counts below include the intercept. The design matrices of M1, M2, M3 and M5 were checked to have full rank on the training set.
- The test metrics MAE, MSE, RMSE and R² are always reported in L/100 km. A model that predicts `log(target)` must apply `np.exp` before calling `evaluate()`.

**BASE** = `engine_size_l + cylinders + gears + model_year + C(fuel_type) + C(trans_type) + C(vehicle_group)`

## 2. Models

### M1 – Single-variable baseline

| Item | Detail |
|---|---|
| Formula | `comb_l100 ~ engine_size_l` |
| Features | `engine_size_l` (2 columns) |
| Transformation | None |
| EDA evidence | r = 0.806; exploratory R² 0.650 (`02_engine_vs_target.png`) |
| Question answered | How well can consumption be predicted from engine size alone? |
| Risks | Ignores fuel type and vehicle group; the mean residual for E is +4.10. |

### M2 – Full specification

| Item | Detail |
|---|---|
| Formula | `comb_l100 ~ BASE` |
| Features | 4 numeric variables + `fuel_type`, `trans_type`, `vehicle_group` (18 columns) |
| Transformation | None |
| EDA evidence | 3.9 L/100 km gap between vehicle groups (`04_class_vs_target.png`); fuel-type residuals from −0.75 to +4.10 (`02_engine_vs_target.png`); lower consumption for AV (`06_trans_vs_target.png`) |
| Question answered | How much error do the specifications beyond engine size remove, compared with the baseline? |
| Risks | VIF of engine size and cylinders is above 6; `gears = 0` for 149 AV vehicles, so the `gears` and AV coefficients must be read together; D and E have few samples. |

### M3 – Without cylinders

| Item | Detail |
|---|---|
| Formula | `comb_l100 ~ BASE − cylinders` |
| Features | M2 without `cylinders` (17 columns) |
| Transformation | None |
| EDA evidence | r = 0.918; VIF 6.43 and 6.36 (`08_engine_vs_cyl.png`) |
| Question answered | Does `cylinders` add predictive information once engine size is known? How much does the engine-size coefficient change? |
| Risks | Possible loss of accuracy, since one cylinder count spans many engine sizes; the engine-size coefficient absorbs the effect of cylinders. |

### M4 – Log target

| Item | Detail |
|---|---|
| Formula | `log(comb_l100) ~ BASE` |
| Features | Same as M2 (18 columns) |
| Transformation | Log target. **Apply `np.exp` to predictions before calling `evaluate()`.** |
| EDA evidence | Skewness 0.749 → −0.158 (`01_target_hist.png`) |
| Question answered | Does a multiplicative (percentage) relationship fit better than an additive one? |
| Risks | Coefficients are read as percentages; do not compare R² on the log scale with the R² of other models; a more symmetric target does not guarantee better residuals, so inspect the residual plot. |

### M5 – Engine size × vehicle group interaction

| Item | Detail |
|---|---|
| Formula | `comb_l100 ~ BASE + engine_size_l:C(vehicle_group)` |
| Features | M2 + 6 interaction columns (24 columns) |
| Transformation | Interaction |
| EDA evidence | Slopes of 1.01–1.94 across groups (`10_engine_by_class.png`) |
| Question answered | Does the effect of engine size differ between vehicle groups once the other variables are included? |
| Risks | Many coefficients and more multicollinearity; `van` (n = 69) is poorly estimated; the single-variable slopes may shrink once other variables are added. |

### Direct comparisons

| Pair | Differs only in |
|---|---|
| M1 ↔ M2 | Specifications beyond engine size |
| M2 ↔ M3 | With / without `cylinders` |
| M2 ↔ M4 | Target transformation (same features; compared in L/100 km) |
| M2 ↔ M5 | Interaction terms |

### Out of scope (mention in the report only)

- **Quadratic in engine size.** The EDA raises R² by only 0.0062 (section 12.2), not enough to justify a separate model.
- **Ridge / Lasso.** A possible extension for the multicollinearity in M5; only a change of `LinearRegression` in the pipeline.

## 3. Notebook requirements

Each model notebook (`notebooks/03_model_M1.ipynb` … `07_model_M5.ipynb`) contains:

1. **Design and rationale:** formula, features, and the EDA figures or numbers that support them.
2. **Shared data:** `preprocess(load_raw(), save=False)` and `split()` from `src/common.py`; never re-split the data.
3. **Shared encoding:** the reference levels above; no `is_cvt` together with `trans_type`.
4. **Test-set evaluation:** `evaluate()` (MAE, MSE, RMSE, R²) in L/100 km.
5. **Cross-validation on the training set:** `KFold(n_splits=5, shuffle=True, random_state=42)`, mean RMSE ± standard deviation.
6. **Coefficients:** a coefficient table (preferably from `statsmodels`, for p-values and 95% confidence intervals) with an interpretation of the main coefficients.
7. **Residual plot:** saved as `results/figures/<model>_residuals.png`.
8. **Commentary:** answer the model's question; compare against M1 (and against M2 for M3–M5); strengths and weaknesses; rely only on the model results and the data.
9. **Hand-off:** the notebook runs end to end without errors, and the model is added to `build_models()` in `src/train.py`.

## 4. Model selection and export

`notebooks/08_comparison_interpretation.ipynb` builds the comparison table, selects the main model and saves it as `models/best_model.pkl`: an sklearn `Pipeline` (one-hot `ColumnTransformer` + `LinearRegression`) whose `predict()` accepts a DataFrame of the original features and returns L/100 km directly. If the main model is M4, wrap it in `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. The app loads this file as-is (see [app_design.md](app_design.md), section 5).

## 5. Team assignment

| Member | Student ID | Responsibility |
|---|---|---|
| Trần Đình Khoa | 24127426 | M1; comparison and main-model selection; data pipeline and EDA |
| Nguyễn Trung Hiếu | 24127370 | M2 |
| Trịnh Tấn Phát | 24127485 | M3 |
| Lê Minh Đức | 24127025 | M4 |
| Lại Minh Thông | 24127127 | M5 |

Suggested order: M1 first, to settle the notebook structure; then M2, which builds the BASE pipeline; M3, M4 and M5 reuse it and can proceed in parallel.
