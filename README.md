# Lab 01 — Predicting Car Fuel Consumption

- **Course:** CSC14005 — Introduction to Machine Learning
- **Group:** 12
- **Institution:** Faculty of Information Technology, University of Science, VNU-HCM

## Team

| Student | Student ID |
|---|---:|
| Trần Đình Khoa | 24127426 |
| Nguyễn Trung Hiếu | 24127370 |
| Trịnh Tấn Phát | 24127485 |
| Lê Minh Đức | 24127025 |
| Lại Minh Thông | 24127127 |

## Project Summary

This project estimates a vehicle's combined fuel consumption in litres per 100 kilometres (L/100 km) from specifications available before testing: engine size, cylinder count, gear count, model year, fuel type, transmission type, and vehicle segment. Five ordinary least-squares regression models compare the contribution of these inputs and test whether the effect of engine size differs between vehicle segments.

The selected model, M5, includes an engine-size-by-segment interaction. On the shared test set it achieves an RMSE of 1.195 L/100 km and an R² of 0.816. Its cross-validation RMSE is 1.237 ± 0.043 L/100 km under five-fold validation and 1.257 ± 0.062 L/100 km under make/model-grouped validation. Predictions describe NRCan's standard test ratings and are intended for comparison between vehicles; they are not estimates of an individual driver's real-world fuel use.

## Data

The project uses Natural Resources Canada's *Fuel Consumption Ratings* for model years 2021–2025. The merged source contains 4,355 rows; after preprocessing, 4,228 vehicles remain. The target is combined consumption (`comb_l100`). The preprocessing removes vehicles whose names contain “Hybrid” or “HEV”; the available fields do not reliably identify every hybrid configuration. Transmission and vehicle segment features are derived from catalogue fields, and columns that leak target information are removed.

The original CSV files are included in `data/raw/`; the cleaned dataset is in `data/processed/fuel_clean.csv`. Source, licence, and file details are documented in [`data/DATA_SOURCE.md`](data/DATA_SOURCE.md). The dataset is published under the [Open Government Licence – Canada](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64).

## Models

| Model | Design | Purpose |
|---|---|---|
| M1 | Engine size only | Establish a single-feature baseline |
| M2 | Full set of seven specifications | Measure the value of the other vehicle attributes |
| M3 | M2 without cylinder count | Test whether cylinders add information beyond engine size |
| M4 | M2 with a log-transformed target | Compare multiplicative and additive effects |
| M5 | M2 with engine-size-by-segment interactions | Allow the engine-size slope to vary by vehicle segment |

All models use the same preprocessing, an 80/20 train/test split (random state 42), and five-fold cross-validation on the training set. Grouped cross-validation keeps rows for a make/model together to assess performance on vehicle models not seen during training. Detailed methods and results are in the [report](report.pdf).

## Application

The Streamlit app compares two catalogue vehicles, allows users to adjust specifications, and shows model predictions alongside available ratings. It also displays predicted consumption trends by engine size and vehicle segment.

## Reproducibility

Use Python 3.10 or later. The saved model was created with scikit-learn 1.9.1; the dependency range is specified in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The included processed data and saved model are sufficient to launch the app:

```bash
streamlit run app/app.py
```

To retrain the five models and regenerate the comparison results:

```bash
python -m src.train
```

The notebooks in `notebooks/` provide the data exploration, individual model analysis, and final comparison.

## Submission Files

- [IEEE-style report (PDF)](report.pdf)
- [Group evaluation](docs/group-evaluation.md)
- [Video presentation](https://drive.google.com/file/d/19USQr3fJ-4HwPStzuyfYCL0OZig2-vxF/view)
- Data, trained model, source code, and analysis notebooks are included in this repository.

## Repository Structure

```text
app/                 Streamlit application
data/                Raw and processed fuel-consumption data
models/              Saved selected model
notebooks/           EDA, model analysis, and comparison
results/             Cleaning log, model metrics, and result figures
src/                 Shared preprocessing and training pipeline
```
