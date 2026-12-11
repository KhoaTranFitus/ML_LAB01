# Data Source

| | |
|---|---|
| **Dataset** | Fuel consumption ratings |
| **Publisher** | Natural Resources Canada (NRCan), Government of Canada |
| **Dataset page** | https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64 |
| **Licence** | Open Government Licence – Canada |

## Files used

Place the English-language files in `data/raw/`.

| Model years used | File | Notes |
|---|---|---|
| 2021–2024 (only these four years are taken from the 2015–2024 file) | `my2015-2024-fuel-consumption-ratings.csv` | Downloaded manually; read as `utf-8`. |
| 2025 | `my2025-fuel-consumption-ratings.csv` | Downloaded manually; read as `cp1252`. |

Both files were processed on 2026-12-01.

## Layout and submission

The raw data is under 1 MB, so the `data/` folder is **submitted inside the archive** instead of through an external link (the assignment, section 4, allows "a folder containing the dataset or a link to the dataset"; a link that cannot be opened costs 50% of the grade).

- `data/raw/`: the two original CSV files, unchanged.
- `data/processed/fuel_clean.csv`: merged and cleaned data. Regenerate it with `preprocess(load_raw())` from `src/common.py`.

## Notes

- Values are measured under Canada's standard test procedure and do not reflect real-world consumption.
- The following columns are **not** used as features because they leak information about the target: City, Highway, Combined (mpg), CO2 emissions, CO2 rating, Smog rating.
- Cleaning rules and their effect on row counts are described in `report.pdf` (section 2.3) and recorded in `results/cleaning_log.csv`.
