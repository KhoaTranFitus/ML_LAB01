# Lab 01 – Predicting Car Fuel Consumption with Linear Regression

**Group:** 12

| Member | Student ID |
|---|---|
| Trần Đình Khoa | 24127426 |
| Nguyễn Trung Hiếu | 24127370 |
| Trịnh Tấn Phát | 24127485 |
| Lê Minh Đức | 24127025 |
| Lại Minh Thông | 24127127 |

## Overview

This project predicts a car's combined fuel consumption (`Combined (L/100 km)`) from its technical specifications: engine size, number of cylinders, transmission, fuel type, vehicle class and model year. It compares five Linear Regression models (M1–M5), selects the best one, and serves it through a Streamlit app that compares two vehicles side by side.

## Data

Fuel Consumption Ratings, Natural Resources Canada (Open Government Portal), model years 2021–2025: 4,355 raw rows, 4,228 after cleaning. Provenance, licence and download link: [`data/DATA_SOURCE.md`](data/DATA_SOURCE.md).

## Models

| ID | Formula | Question |
|---|---|---|
| M1 | `comb_l100 ~ engine_size_l` | How far does engine size alone go? |
| M2 | `comb_l100 ~ BASE` | What do the other specifications add? |
| M3 | `comb_l100 ~ BASE − cylinders` | Does `cylinders` add information beyond engine size? |
| M4 | `log(comb_l100) ~ BASE` | Does a multiplicative relationship fit better? |
| M5 | `comb_l100 ~ BASE + engine_size_l × vehicle_group` | Does the engine-size effect differ by vehicle group? |

`BASE` = engine size, cylinders, gears, model year, plus one-hot fuel type, transmission type and vehicle group. Details: `report.pdf`, section 3.

## Repository Structure

```
.
├── README.md
├── report.pdf                   # Final report
├── requirements.txt
├── pytest.ini
├── app/
│   ├── app.py                   # Streamlit app
│   └── logic.py                 # Vehicle selection, model inputs and comparison data
├── data/
│   ├── DATA_SOURCE.md           # Provenance and submission notes
│   ├── raw/                     # Original CSV files (never edited)
│   └── processed/               # Merged and cleaned data (fuel_clean.csv)
├── models/                      # Trained models (.pkl)
├── notebooks/
│   ├── 01_data_description.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_model_M1.ipynb … 07_model_M5.ipynb
│   └── 08_comparison_interpretation.ipynb
├── report/
│   └── figures/                 # Figures used in the report
├── results/
│   ├── cleaning_log.csv         # Row counts after each cleaning step
│   ├── comparison.csv           # Metrics of all models (written by src/train.py)
│   ├── model_selection.csv      # Comparison table and selected model (written by notebook 08)
│   └── figures/
├── src/
│   ├── config.py                # Paths and constants
│   ├── features.py              # Transmission parsing, vehicle-class grouping, hybrid flag
│   ├── common.py                # load / preprocess / split / evaluate shared by all models
│   ├── model_pipelines.py       # BASE preprocessing and the M2 / M5 pipelines
│   └── train.py                 # Trains every model, saves the comparison table and best model
└── tests/
```

## Getting Started

Requires Python 3.10 or later (developed on 3.13).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the pipeline from the repository root:

```bash
# 1. Make sure the two raw CSV files are in data/raw/ (see data/DATA_SOURCE.md)
# 2. Train and compare all models
python -m src.train

# 3. Launch the app
streamlit run app/app.py

# Optional: run the tests
pytest -q
```

Notebooks are meant to be run in order (`01` → `08`) from the `notebooks/` directory.

The full write-up (data, model design, evaluation, application) is in `report.pdf`.
