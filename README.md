<div align="center">

# credit-default-pd-model

A machine learning project that predicts borrower Probability of Default (PD) on the Give Me Some Credit (GMSC) dataset, with Optuna hyperparameter tuning, isotonic probability calibration and SHAP explainability.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-blue?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![Optuna](https://img.shields.io/badge/Tuning-Optuna-lightgrey)
![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

---

## Overview

The project trains Logistic Regression, XGBoost and LightGBM models on the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) dataset, optionally tunes them with Optuna, and picks the best on validation ROC-AUC. It then calibrates the probabilities (isotonic or Platt) and explains predictions with SHAP. Everything runs locally.

---

## Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Train](#train)
- [Predict](#predict)
- [Feature Engineering & Preprocessing](#feature-engineering--preprocessing)
- [Results](#results)
- [Explainability (SHAP)](#explainability-shap)
- [Tests](#tests)

## Dataset

**Give Me Some Credit (GMSC)**, a Kaggle credit risk dataset.

| Property | Value | Notes |
|---|---|---|
| **Total Samples** | 150,000 | 105,000 Train / 22,500 Val / 22,500 Test |
| **Features** | 10 raw borrower attributes | Financial utilization, age, debt ratio, income, delinquencies |
| **Target Variable** | `SeriousDlqin2yrs` | Binary (1 = Serious delinquency, 0 = Otherwise) |
| **Class Imbalance** | 6.68% Positive Rate | Handled via `scale_pos_weight` $\approx 13.96$ |
| **Missingness** | `MonthlyIncome` (19.8%), `NumberOfDependents` (2.6%) | Handled via median imputation with missingness flags |

## Project Structure

```
credit-default-pd-model/
├── config.py              # default paths, random seed, target column
├── train.py               # training command-line entry point
├── predict.py             # prediction command-line entry point and API
├── training/
│   ├── data.py            # data loading and stratified splitting
│   ├── pipeline.py        # training, selection, calibration and evaluation
│   └── artifacts.py       # save models and metrics
├── data_processing/
│   ├── features.py        # deterministic feature engineering
│   └── preprocessing.py   # cleaning, imputation, clipping, scaling pipeline
├── modeling/
│   ├── models.py          # model builders (logistic, XGBoost, LightGBM)
│   ├── tuning.py          # Optuna hyperparameter search
│   └── calibration.py     # isotonic / Platt probability calibration
├── evaluation/
│   ├── metrics.py         # ROC-AUC, PR-AUC, Brier, Brier skill score
│   └── explain.py         # SHAP global importance and borrower risk drivers
├── examples/
│   └── borrower.json      # sample prediction input
├── tests/                 # pytest unit tests
├── data/                  # put cs-training.csv here (CSV is git-ignored)
├── artifacts/             # trained model output (contents are git-ignored)
├── requirements.txt       # pip dependencies
└── pyproject.toml, uv.lock
```

## Setup

Requires Python 3.11+. Use [uv](https://docs.astral.sh/uv/) (recommended) or pip.

With uv:

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

With pip, run the commands below without the `uv run` prefix (for example `python train.py`).

Download `cs-training.csv` from the Kaggle competition and save it as `data/cs-training.csv`.

## Train

```bash
uv run python train.py --data-path data/cs-training.csv --model-dir artifacts --model all --tune --tune-trials 50
```

Options: `--model {logistic,xgboost,lightgbm,all}`, `--tune`, `--tune-trials N`, `--calibration-method {isotonic,platt}`, `--val-size`, `--test-size`, `--random-state`.

Output in `artifacts/`: `model.joblib`, `preprocessor.joblib`, `calibrator.joblib`, and `metrics.json` (validation and test metrics, SHAP top features, tuned parameters).

## Predict

A ready-to-use example is available at `examples/borrower.json`:

```bash
uv run python predict.py --model-dir artifacts --input examples/borrower.json --explain
```

You can also create a JSON file containing one borrower (or a list) with the 10 raw columns:

```json
{
  "RevolvingUtilizationOfUnsecuredLines": 0.766,
  "age": 45,
  "NumberOfTime30-59DaysPastDueNotWorse": 2,
  "DebtRatio": 0.80,
  "MonthlyIncome": 9120,
  "NumberOfOpenCreditLinesAndLoans": 13,
  "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 6,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfDependents": 2
}
```

```bash
uv run python predict.py --model-dir artifacts --input borrower.json [--explain]
```

From Python:

```python
from predict import load_artifacts, predict

artifacts = load_artifacts("artifacts")
print(predict(borrower_dict_or_list, artifacts, explain=True))
```

Each result has `pd` (calibrated probability), `status` (`DECLINED` if `pd >= RISK_THRESHOLD`, default 0.10, set via the `RISK_THRESHOLD` environment variable), `model_version`, and `risk_drivers`. SHAP risk drivers are returned for declined borrowers or when `--explain` / `explain=True` is set. They are only available for tree models (XGBoost, LightGBM).

## Feature Engineering & Preprocessing

### Deterministic Features
These features are computed with fixed formulas, so nothing is learned from the data:
- `MonthlyIncome_missing`, `NumberOfDependents_missing` (Missingness indicators)
- `TotalDelinquencyCount` (Sum of 30-59, 60-89, and 90+ day late counts)
- `HasDelinquency`, `SevereDelinquency` (Binary risk flags)
- `RealEstateLoanRatio`, `IncomePerCreditLineLoan`, `PercentageTimePastDue`

### Leakage-Free Preprocessing Pipeline
```
Raw Borrower Attributes
        │
        ▼
GMSCDataCleaner (Drops IDs, cleans invalid age <= 0, computes features)
        │
        ▼
SimpleImputer (Median imputation fitted on X_train only)
        │
        ▼
QuantileClipper (0.5th – 99.5th percentile bounds fitted on X_train only)
        │
        ▼
RobustScaler (Centres on median, scales by IQR)
```

## Results

Results from training on the full GMSC training file with:

```bash
uv run python train.py --model all --tune --tune-trials 20
```

Split: 105,000 train / 22,500 validation / 22,500 test, stratified, `random_state=42`. Your numbers may differ slightly with a different number of tuning trials.

### Validation Leaderboard

| Model | ROC-AUC | PR-AUC | Brier Score |
|---|---|---|---|
| **LightGBM (tuned, selected)** | **0.8729** | **0.4150** | 0.1419 |
| XGBoost (tuned) | 0.8723 | 0.4110 | 0.1407 |
| Logistic Regression | 0.8678 | 0.3982 | 0.1443 |

The best model is chosen by validation ROC-AUC.

### Test Set (LightGBM)

| Metric | Raw | Isotonic-calibrated |
|---|---|---|
| ROC-AUC | 0.8725 | 0.8716 |
| PR-AUC | 0.4109 | 0.3920 |
| Brier Score | 0.1422 | **0.0487** |

The raw scores are inflated by class weighting (`scale_pos_weight`), so the raw Brier score is high. Isotonic calibration, fitted on the validation set, brings the probabilities back in line with the real default rate. The Brier Skill Score of the calibrated model is **0.2199**.

## Explainability (SHAP)

SHAP values show how much each feature pushes a borrower's predicted PD up or down. The project uses them in two places:

- **Global importance** (`train.py`): mean |SHAP| on the test set, saved to `metrics.json`.
- **Per-borrower risk drivers** (`predict.py`): the top 3 features raising a borrower's risk, returned for declined borrowers or when `--explain` is set. These work like the reasons given in a credit adverse-action notice.

### Top Features (LightGBM, test set)

| Rank | Feature | Mean \|SHAP\| | Description |
|---|---|---|---|
| 1 | `RevolvingUtilizationOfUnsecuredLines` | 0.6606 | Credit card / revolving line utilization |
| 2 | `TotalDelinquencyCount` | 0.3498 | Combined past-due events |
| 3 | `age` | 0.2488 | Borrower age |
| 4 | `HasDelinquency` | 0.1716 | Any prior late payment |
| 5 | `NumberOfOpenCreditLinesAndLoans` | 0.1124 | Open credit accounts |

## Tests

```bash
uv run pytest
```
