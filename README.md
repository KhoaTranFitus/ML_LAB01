# Lab 01 – Predicting Car Fuel Consumption with Linear Regression

**Group:** [Group ID]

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

`BASE` = engine size, cylinders, gears, model year, plus one-hot fuel type, transmission type and vehicle group. Details: [`docs/model_design.md`](docs/model_design.md).

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── pytest.ini
├── app/
│   ├── app.py                   # Streamlit app
│   └── assets/
├── data/
│   ├── DATA_SOURCE.md           # Provenance and submission notes
│   ├── raw/                     # Original CSV files (never edited)
│   └── processed/               # Merged and cleaned data (fuel_clean.csv)
├── docs/                        # Project documentation (see docs/README.md)
├── models/                      # Trained models (.pkl)
├── notebooks/
│   ├── 01_data_description.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_model_M1.ipynb … 07_model_M5.ipynb
│   └── 08_comparison_interpretation.ipynb
├── report/
│   ├── report_outline.md
│   └── figures/
├── results/
│   ├── cleaning_log.csv         # Row counts after each cleaning step
│   ├── comparison.csv           # Metrics of all models (written by src/train.py)
│   └── figures/
├── src/
│   ├── config.py                # Paths and constants
│   ├── features.py              # Transmission parsing, vehicle-class grouping, hybrid flag
│   ├── common.py                # load / preprocess / split / evaluate shared by all models
│   └── train.py                 # Trains every model, saves the comparison table and best model
├── tests/
└── video/                       # Demo video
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

## Documentation

| Document | Contents |
|---|---|
| [`docs/decisions.md`](docs/decisions.md) | Project decisions, open questions, submission checklist |
| [`docs/data_and_eda.md`](docs/data_and_eda.md) | Cleaning pipeline, features, key EDA findings |
| [`docs/model_design.md`](docs/model_design.md) | Model specifications, notebook requirements, team assignment |
| [`docs/app_design.md`](docs/app_design.md) | Streamlit app design |
| [`report/report_outline.md`](report/report_outline.md) | Report outline |
