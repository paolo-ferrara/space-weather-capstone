# Probabilistic Forecasting of Geomagnetic Storms for Cost-Weighted Aviation Decision Support

QM 640 Data Analytics Capstone — Walsh College — Paolo Ferrara

## Problem

Trans-polar and high-latitude flights have to commit to a route hours ahead, while the geomagnetic
conditions that degrade HF radio and GNSS integrity are still uncertain. Re-routing is expensive;
flying into a disturbance is more expensive. This project estimates, at each hourly decision point,
the probability that disturbance over the following 24 hours crosses two operational thresholds
(Kp ≥ 5 and Kp ≥ 7), predicts storm depth as minimum Dst, and then asks the question a probability
alone cannot answer: how much the forecast is worth once an explicit cost of acting and cost of not
acting are attached to it.

Whether the probabilities are honest is treated as something to be measured and not asserted, so the
repository reports calibration slope, intercept and a Brier decomposition alongside the usual
ranking metrics.

The artefacts live here: data pipeline, analysis code, figures and result tables. The written report
goes through the course and is not versioned in this repository.

## Data source (public, non-Kaggle, no human subjects)

- **NASA/GSFC OMNI2 hourly**, supplying both predictors and targets from solar wind, IMF and
  geomagnetic indices: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/ (files `omni2_YYYY.dat`)
- **Field definitions**: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
- Coverage: **1996-01-01 to 2025-12-31**, hourly, **262,992 rows**, spanning roughly two and a half
  solar cycles.

The yearly source files come to roughly 82 MB and are not versioned; `src/fetch_omni2.py` rebuilds
them. The **cleaned analysis dataset is versioned** as a 6.3 MB Parquet file, so the numbers below
can be checked without downloading anything.

| Where | What |
|---|---|
| Raw data | `data/omni2_2003_sample.dat` (one sample year) plus `src/fetch_omni2.py` for 1996–2025 |
| Processed data | `data/processed/omni2_clean_1996_2025.parquet` |
| Cleaning log | `data/processed/cleaning_log/*.csv` |
| Code | `src/*.py` |
| Figures | `images/fig01…fig17*.png`, 300 dpi |
| Result tables | `results/*.csv`, `results/*.json`, `results/*run_log.txt` |

## Repository structure

```
space-weather-capstone/
├── data/
│   ├── omni2_2003_sample.dat            # one sample year; full set via src/fetch_omni2.py
│   ├── omni2_FORMAT.txt                 # official field definitions
│   ├── README.md                        # source and download instructions
│   └── processed/
│       ├── omni2_clean_1996_2025.parquet   # cleaned, labelled analysis dataset
│       └── cleaning_log/*.csv              # index audit, physical screen, missingness
├── src/
│   ├── fetch_omni2.py                   # download 1996–2025
│   ├── omni2_parser.py                  # OMNI2 -> labelled DataFrame, 24 h forecast labels
│   ├── clean.py                         # quality control -> processed dataset + cleaning log
│   ├── solar_cycle.py                   # cycle-phase labelling; independent storm events
│   ├── features.py                      # 386 causal features (coupling, lags, recurrence, …)
│   ├── test_leakage.py                  # three causality tests over the feature pipeline
│   ├── eda.py                           # exploratory figures and tables
│   ├── models.py                        # baselines, models, hypothesis tests   (Kp ≥ 5)
│   ├── severe.py                        # the same protocol at the severe threshold (Kp ≥ 7)
│   ├── inference.py                     # tests recomputed on effectively independent units
│   ├── reliability.py                   # Brier decomposition, calibration slope/intercept, ECE
│   ├── decision.py                      # cost-loss model, cost-optimal threshold, value score
│   ├── advisory.py                      # regime-conditioned advisory and the decision comparison
│   ├── pipeline_diagram.py              # the research-framework diagram
│   └── viz.py                           # figure style and colour palette
├── notebooks/
│   └── 01_analysis_walkthrough.ipynb    # narrative walkthrough; imports src/, stored with outputs
├── images/                              # every figure, 300 dpi
├── results/                             # metric tables, coefficients, hypothesis tests, run logs
└── README.md
```

## Reproduce

```bash
pip install numpy pandas pyarrow matplotlib scikit-learn statsmodels

python src/fetch_omni2.py        # 1996–2025 into ./omni2_raw/   (~82 MB)
python src/clean.py              # -> data/processed/ + cleaning log
python src/test_leakage.py       # three causality tests; must print "all causality tests passed"
python src/eda.py                # -> exploratory figures, results/*.csv
python src/models.py             # -> results/rq1…rq3                        (~15 min)
python src/inference.py          # -> results/rq2_hac_*, rq3_effective_*     (seconds)
python src/reliability.py        # -> results/rq1_calibration_*              (seconds)
python src/decision.py           # -> results/rq4_*                          (~2 min)
python src/advisory.py           # -> results/rq4_advisory_*                 (~2 min)
python src/severe.py             # -> results/rq1_severe_*                   (~13 min)
python src/pipeline_diagram.py   # -> the framework diagram
```

Everything is deterministic under `SEED = 42`. `models.py` and `severe.py` each fit the full model
and take minutes; the rest finishes quickly because it reads the stored predictions. Determinism is
checked and not merely claimed: `decision.py` refits the classifier and asserts that its output
matches the stored predictions bit for bit before any policy is costed against it.

The analysis sits in `src/` modules instead of notebooks, so every figure and table comes from a
scripted step that can be re-run and diffed. `notebooks/01_analysis_walkthrough.ipynb` is a reading
path through the same work: it imports these modules without duplicating them, re-runs the causality
tests, and shows the figures in order. It is committed with its outputs and can be read on GitHub
without being executed.

## Method in one paragraph

Every label covers the window (*t*, *t* + 24 h] opening strictly after the decision hour *t*, so no
label can overlap the features that predict it. Validation runs forward in time, fitting on
1996–2015, choosing thresholds on 2016–2019 and testing on 2020–2025, because neighbouring hours
share a label window and a random split would scatter near-copies of test rows through the training
set. `src/test_leakage.py` enforces this mechanically: it rebuilds the design matrix from a
truncated record and requires every feature value to be unchanged, confirms the label window opens
after the decision hour, and confirms that gap filling never reaches forward to a later observation.

## Results

Out-of-time test period 2020–2025, *n* = 52,584 hours.

**Storm onset, Kp ≥ 5**, prevalence 9.21 %:

| Model | ROC-AUC | PR-AUC | Brier | BSS vs climatology |
|---|---|---|---|---|
| Climatology | 0.500 | 0.092 | 0.0839 | 0.000 |
| Persistence | 0.750 | 0.299 | 0.0738 | 0.121 |
| Logistic regression | 0.837 | 0.504 | 0.0623 | 0.257 |
| Gradient boosting | **0.843** | **0.527** | **0.0615** | **0.267** |

Gradient boosting is ahead of persistence by ΔROC-AUC = 0.093, 95 % CI [0.066, 0.120], *p* < .001 on
a weekly block bootstrap over 314 blocks.

**Severe storms, Kp ≥ 7**, prevalence 1.31 %:

| Model | ROC-AUC | PR-AUC | Brier | BSS vs climatology |
|---|---|---|---|---|
| Climatology | 0.500 | 0.013 | 0.0129 | 0.000 |
| Persistence | 0.829 | 0.209 | 0.0114 | 0.120 |
| Logistic regression | **0.863** | 0.331 | 0.0112 | 0.137 |
| Gradient boosting | 0.848 | **0.332** | **0.0106** | **0.176** |

Here the gain over persistence is ΔROC-AUC = 0.019, 95 % CI [−0.030, 0.071], *p* = .203, which does
not reject the null. The reason is visible in the table: persistence is far stronger at this
threshold than at onset, because severe storms grow out of conditions that are already disturbed.
The evidence rests on the 20 independent severe events inside the test window and not on the 688
positive hours, which are those same events repeated by the 24-hour label window. A negative result
on 20 events is a limit of the available sample and should not be read as an absence of skill.

**Calibration.** The gradient-boosting probabilities are too flat: slope 0.740 against the ideal of
1.0, intercept −0.339, ECE 0.024. Platt scaling lifts the slope to 0.896 while moving the intercept
further from zero, so post-hoc correction transfers the shape of the calibration curve across base
rates but not its level.

**Decision value.** With mitigation costed at USD 8,600 per re-routed flight and a cost ratio of
0.10, expected cost falls from USD 7,920.62 per exposed flight under the best constant policy to
USD 4,352.34 under the forecast. The saving is USD 3,568.28 per flight, with a 95 % CI of
[2,721, 4,511] and a value score of 0.501. The cost ratio is swept from 0.02 to 0.50 because the base case sits where the value score
is structurally at its maximum, so the sweep is the result and the base case is one point on it.

**Advisory layer.** Conditioning the threshold on the recent storm regime raises the share of
ex-post cost-optimal decisions from 0.804 to 0.822 over 721 scenarios sampled at a 73-hour
spacing, and it costs USD 226.63 more per flight. The paired McNemar test gives exact
*p* = .012. Both halves of that result are stated here and in the written report.

## References

The bibliography holds 23 sources in APA 7 form and is carried in the written report.
