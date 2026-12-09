# Project Decisions

This is the single record of decisions that shape the dataset, preprocessing and modelling. Row counts come from `results/cleaning_log.csv` and the notebooks `01_data_description.ipynb` and `02_eda.ipynb` (run on 2026-12-01). Related documents: [data_and_eda.md](data_and_eda.md), [model_design.md](model_design.md).

Decisions fall into two groups:

- **D – Agreed decisions.** Made jointly by the team; changing one requires a team discussion and a full re-run.
- **N – Implementation decisions.** Made while implementing; listed so the team can review them.

## 1. Agreed decisions (D1–D11)

| ID | Decision | Rationale | Rows / columns affected |
|---|---|---|---|
| D1 | Use model years 2021–2025. | Team decision. | Combined file has 10,060 rows, of which 3,654 are kept (2021: 970, 2022: 976, 2023: 919, 2024: 789). The 2025 file has 701 rows. Total: 4,355. |
| D2 | Use the two English-language CSV files downloaded manually into `data/raw/`; do not download more. | Team decision. | 2 files, 15 columns each. |
| D3 | Drop hybrid vehicles (model name contains `hybrid` or `HEV`). | Team decision. | 127 rows dropped (45 distinct make + model names): 2021: 16, 2022: 21, 2023: 25, 2024: 30, 2025: 35. 4,228 rows remain. See N9. |
| D4 | Rare fuel types E and N: drop a type if it has < 1% of rows, keep it if ≥ 1% (measured after D3). | Team decision. | E: 53 rows = 1.25% → **kept**. N: 0 rows, nothing to drop. 0 rows dropped. |
| D5 | Drop only fully identical rows; keep configurations repeated across years. | Team decision. | 0 exact duplicates. After cleaning, 1,061 configurations appear in ≥ 2 years, covering 2,820 of 4,228 rows (66.7%); all are kept. |
| D6 | Keep outliers and report them only. | Team decision. | 36 rows (0.85%) have \|standardised residual\| > 3 in the exploratory regression on engine size (34 above, 2 below); 0 rows dropped. |
| D7 | Fit five Linear Regression models (M1–M5) with no fallback model. | The assignment requires at least as many models as team members (5); each model tests one hypothesis from the EDA. | See [model_design.md](model_design.md). |
| D8 | Use local git only: no new repository, no automated pushes. | Team decision. | See N1. |
| D9 | Encode CVT transmissions as `trans_type = "AV"`, `is_cvt = 1`, `gears` = the number in the code, or 0 if absent. | Team decision. | 394 AV rows: 149 without a gear count (`gears = 0`), 245 with one (AV1: 28, AV6: 39, AV7: 38, AV8: 105, AV10: 35). |
| D10 | Vehicle classes missing from the mapping table fall back to a keyword rule. | Team decision. | After N4, all 15 vehicle classes match the main table; 0 rows use the keyword rule. |
| D11 | Missing feature values: drop the row if < 1% of rows are affected, otherwise impute the median (numeric) or mode (categorical). | Team decision. | No feature has missing values; 0 rows affected. (Only `co2_rating` and `smog_rating` have gaps in the older years of the combined file, and both columns are dropped.) |

Six target-leakage columns are also removed: `city_l100`, `hwy_l100`, `comb_mpg`, `co2_gkm`, `co2_rating`, `smog_rating`. The result, `data/processed/fuel_clean.csv`, has 4,228 rows and 13 columns.

## 2. Implementation decisions (N1–N15)

| ID | Decision | Rationale | Rows / columns affected |
|---|---|---|---|
| N1 | Work on the existing git repository and its existing `origin` remote. Do not alter the remote and do not push from automated tooling. Keep the existing git `user.name` / `user.email`. | Respects the current configuration and D8. | 0 |
| N2 | The 2025 file **does** contain a `Model year` column (the original brief said it did not); use it. The code still appends 2025 if the column is missing or empty. | Matches the actual data. | 701 rows |
| N3 | Read the 2025 file as `cp1252`. Normalise model names: collapse repeated whitespace, `é` → `e`, `Coup` → `Coupe`. | The 2025 file writes "Coupé" while the combined file writes "Coup " (the é was lost); unifying the spelling lets configurations be compared across years. | Column `model`; 227 rows contain "Coupe" after merging. |
| N4 | Rename "Sport utility vehicle" to "SUV" before mapping vehicle classes. | The data uses the long form but the mapping table uses "SUV"; without the rename the code raises an error. | 1,642 rows after cleaning (`suv_small` 932, `suv_standard` 710). |
| N5 | `preprocess(df)` returns a DataFrame. `return_log=True` also returns the cleaning log; `save=False` prevents writing to disk (used by tests). | Keeps the existing `src/train.py` working. | 0 |
| N6 | `get_feature_lists()` returns a tuple `(numeric, categorical, binary)`. `is_cvt` stays in the data, but models that one-hot encode `trans_type` **must not** also use `is_cvt`. | `is_cvt` duplicates `trans_type = AV` exactly (a 19-column design matrix has rank 18). | 1 column at model design time |
| N7 | Keep `AV1` as `gears = 1`, as D9 specifies. | D9: use the number in the code. | 28 rows |
| N8 | Invalid transmission codes give NA for `trans_type` and `gears`, and the row is dropped and logged. | Simplest option; the drop is logged. | 0 rows (every code is valid) |
| N9 | Apply D3 exactly as written; do **not** extend it. Suspected hybrids whose names lack "Hybrid" / "HEV" are kept and only reported. | D3 is an agreed decision. | 75 rows match suspicious names (Prius, Niro, Insight, Venza, Sienna, Lexus …h/…h+); 70 rows have city ≤ highway consumption (the two sets may overlap). |
| N10 | Add `pytest.ini` (so `pytest -q` can import `src`) and ignore `.pytest_cache/`. | Allows running tests from the repository root. | 0 |
| N11 | Use a `.venv` with Python 3.13; keep `>=` version constraints in `requirements.txt`. | Follows the existing file. | 0 |
| N12 | Figures 02 and 10 use one panel per group (grey background = all data) instead of overlaid colours. Panel 8 of figure 10 plots the slope with a 95% confidence interval. | Overlaying 4–7 colours on a scatter plot is hard to read. | 0 |
| N13 | Commit the two raw CSV files and `fuel_clean.csv`. Do not commit `fuel_merged.csv`: it is only the two raw files concatenated, no code uses it, and `load_raw()` recreates it. | `.gitignore` does not block them; the raw files are about 0.9 MB. | The six leakage columns remain only in the raw files. |
| N14 | Submit the `data/` folder inside `Group [Group-ID].zip` rather than a Google Drive link. | The assignment (section 4) allows a dataset folder; Drive is only for very large data, and this data is under 1 MB. An inaccessible link costs 50% of the grade. | 0 |
| N15 | Do not extend D3. Suspected hybrids (N9) are kept in the data and reported as a limitation in the report. | Team decision (2026-12-09), resolves open question 1. | 0 rows changed; data and models unchanged. |

## 3. Open questions

**Resolve early (they affect the model results):**

1. **[Resolved 2026-12-09: N15, D3 not extended.]** **Suspected hybrids remain in the data (N9).** Rule D3 only catches "Hybrid" / "HEV" in the name. 75 rows still have suspicious names and 70 rows have city ≤ highway consumption (`02_eda.ipynb`, section 15). The second signal also flags some vehicles that do not look like hybrids by name, so it is not conclusive. The team should decide whether to extend D3; if so, everything must be re-run.
2. **Configurations repeated across years (D5).** 57.7% of test rows share make, model, specification and target with a training row, and 33.5% of test rows match a training row on every feature (including year) and on the target. Test metrics may therefore be optimistic for entirely new vehicles. Suggestion: keep the shared `split()` and additionally report `GroupKFold` grouped by (`make`, `model`) for comparison.
3. **Few distinct feature combinations.** Without `model_year`, the 4,228 rows contain only 393 distinct feature combinations. Many vehicles are identical as far as the model can see, and the error between them is variance the model cannot explain.

**Implementation decisions awaiting confirmation:**

- N7: `AV1` is mapped to `gears = 1` (28 rows). Should every AV vehicle use `gears = 0` instead?
- N8: invalid transmission codes cause the row to be dropped (currently none).
- N9: the hybrid rule is not extended (question 1 above). **Confirmed by N15.**
- N12: how figures 02 and 10 are laid out.
- N13: CSV files are committed to git.
- N14: the `data/` folder is submitted in the archive instead of a Drive link.

## 4. Submission checklist

1. Fill in the Group ID in `README.md` and in the archive name.
2. Re-run all notebooks and write the commentary in your own words: the assignment (section 1) allows AI only as a reference, and over-reliance can cost up to 50% of the grade.
3. If a GitHub link is submitted instead of the code folder, check that the repository opens in a private browser window (a broken link costs 50% of the grade).
