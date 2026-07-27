# Calibrated Probabilistic Forecasting of Geomagnetic Storms for High-Latitude Aviation

QM 640 Data Analytics Capstone — Walsh College — Paolo Ferrara

## Problem

High-latitude / trans-polar flight operations must make costly **go / mitigate** decisions under
uncertainty when a geomagnetic storm may degrade HF communications and GNSS integrity. This project
develops a **calibrated probabilistic** model that, at each hourly decision point, estimates the
probability that geomagnetic disturbance over the next 24 hours reaches operational thresholds
(Kp ≥ 5, Kp ≥ 7) and forecasts storm severity (minimum Dst), and evaluates an **agentic, cost-aware
decision layer** by the reduction in expected operational cost.

This repository holds the reproducible artefacts (data pipeline, analysis code, figures, result
tables). The written report is submitted through the course and is not versioned here.

## Data source (public, non-Kaggle, no human subjects)

- **NASA/GSFC OMNI2 hourly** — solar wind + IMF + geomagnetic indices (predictors **and** targets):
  https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/  (files `omni2_YYYY.dat`)
- **Field definitions / data dictionary**: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
- Study period: **1996-01-01 to 2025-12-31**, hourly, **262,992 rows** (~2.5 solar cycles).

The raw yearly files (~82 MB) are not versioned; rebuild them with `src/fetch_omni2.py`. The
**cleaned analysis dataset is versioned** as a 6.3 MB Parquet file, so every result below can be
reproduced without re-downloading anything.

| Where | What |
|---|---|
| Raw data | `data/omni2_2003_sample.dat` (sample year) + `src/fetch_omni2.py` for the full 1996–2025 set |
| Processed / clean data | `data/processed/omni2_clean_1996_2025.parquet` |
| Cleaning log | `data/processed/cleaning_log/*.csv` |
| Code | `src/*.py` |
| Notebooks | `notebooks/01_data_understanding.ipynb` |
| Figures | `images/fig01…fig12*.png` |
| Result tables | `results/*.csv`, `results/*.json`, `results/run_log.txt` |

## Repository structure

```
space-weather-capstone/
├── data/
│   ├── omni2_2003_sample.dat            # sample year (full set via src/fetch_omni2.py)
│   ├── omni2_FORMAT.txt                 # official field definitions (data dictionary)
│   ├── README.md                        # data source + download instructions
│   └── processed/
│       ├── omni2_clean_1996_2025.parquet   # cleaned, labelled analysis dataset
│       └── cleaning_log/*.csv              # index audit, physical screen, missingness
├── notebooks/
│   └── 01_data_understanding.ipynb      # load, build labels, initial EDA
├── src/
│   ├── fetch_omni2.py                   # download the full 1996–2025 dataset
│   ├── omni2_parser.py                  # OMNI2 -> labelled DataFrame + 24 h forecast labels
│   ├── clean.py                         # quality control -> processed dataset + cleaning log
│   ├── solar_cycle.py                   # solar-cycle phase labelling; independent storm events
│   ├── features.py                      # 386 causal features (coupling, lags, recurrence, …)
│   ├── test_leakage.py                  # three causality tests over the feature pipeline
│   ├── eda.py                           # Figures 2–8 and the EDA result tables
│   ├── models.py                        # baselines, models, calibration, hypothesis tests
│   ├── pipeline_diagram.py              # Figure 1, the research framework
│   └── viz.py                           # figure style and the validated colour palette
├── images/                              # Figures 1–12 (300 dpi)
├── results/                             # metric tables, coefficients, hypothesis tests, run log
└── README.md
```

## Reproduce

```bash
pip install numpy pandas pyarrow matplotlib scikit-learn statsmodels

python src/fetch_omni2.py        # 1996–2025 into ./omni2_raw/  (~82 MB)
python src/clean.py              # -> data/processed/ + cleaning log
python src/test_leakage.py       # three causality tests; must print "all causality tests passed"
python src/eda.py                # -> images/fig02…fig08, results/*.csv
python src/models.py             # -> images/fig09…fig12, results/rq1…rq3
python src/pipeline_diagram.py   # -> images/fig01
```

`src/models.py` takes roughly 15 minutes on a laptop CPU; everything else runs in under a minute.
Results are deterministic (`SEED = 42`).

## Method in one paragraph

Targets are built at every hourly decision point *t* over the window (*t*, *t* + 24 h], so the label
is strictly disjoint from the features. Validation is strictly chronological — train 1996–2015,
calibrate 2016–2019, test 2020–2025 — because hourly rows sharing a label window are not
exchangeable and a random split would place near-duplicates of test hours in the training set.
`src/test_leakage.py` enforces the discipline mechanically: it rebuilds the design matrix on a
truncated record and asserts that no feature value changes, verifies the label window opens strictly
after the decision hour, and verifies the gap fill never uses a later observation.

## Headline preliminary result

Out-of-time test period 2020–2025, *n* = 52,584 hours, storm prevalence 9.21 %:

| Model | ROC-AUC | PR-AUC | Brier | BSS vs climatology |
|---|---|---|---|---|
| Climatology | 0.500 | 0.092 | 0.0839 | 0.000 |
| Persistence | 0.750 | 0.299 | 0.0738 | 0.121 |
| Logistic regression | 0.837 | 0.504 | 0.0623 | 0.257 |
| Gradient boosting | **0.843** | **0.527** | **0.0615** | **0.267** |

Gradient boosting beats persistence by ΔROC-AUC = 0.093, 95 % CI [0.066, 0.120], *p* < .001 by a
weekly block bootstrap over 314 blocks. Details and the remaining research questions are in the
Interim Report.

## References

The full bibliography (18 sources, APA 7) is in the course report.
