# credit-default-pd-model

A machine learning project that predicts borrower Probability of Default (PD) on the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (GMSC) dataset. It trains Logistic Regression, XGBoost and LightGBM models, optionally tunes them with Optuna, picks the best on validation ROC-AUC, calibrates the probabilities (isotonic or Platt), and explains predictions with SHAP. Everything runs locally.

## Contents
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

**Give Me Some Credit (GMSC)** — Kaggle / Industry Benchmark Credit Risk Dataset.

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
├── train.py               # train, calibrate, evaluate and save the model
├── predict.py             # load a saved model and score borrowers
├── data_processing/
│   ├── features.py        # deterministic feature engineering
│   └── preprocessing.py   # cleaning, imputation, clipping, scaling pipeline
├── modeling/
│   ├── models.py          # model builders (logistic, XGBoost, LightGBM)
│   ├── tuning.py          # Optuna hyperparameter search
│   └── calibration.py     # isotonic / Platt probability calibration
├── evaluation/
│   ├── metrics.py         # ROC-AUC, PR-AUC, Brier, Brier skill score
│   └── explain.py         # SHAP global importance and per-borrower drivers
├── tests/                 # pytest unit tests
├── data/                  # put cs-training.csv here (git-ignored)
├── artifacts/             # trained model output (git-ignored)
└── pyproject.toml, uv.lock
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Download `cs-training.csv` from the Kaggle competition and save it as `data/cs-training.csv`.

## Train

```bash
uv run python train.py --data-path data/cs-training.csv --model-dir artifacts --model all --tune --tune-trials 50
```

Options: `--model {logistic,xgboost,lightgbm,all}`, `--tune`, `--tune-trials N`, `--calibration-method {isotonic,platt}`, `--val-size`, `--test-size`, `--random-state`.

Output in `artifacts/`: `model.joblib`, `preprocessor.joblib`, `calibrator.joblib`, and `metrics.json` (validation and test metrics, SHAP top features, tuned parameters).

## Predict

Save one borrower (or a list) as JSON with the 10 raw columns:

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
All feature transformations are strictly deterministic with zero learned parameters:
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

Three candidate algorithms were optimized and evaluated on a held-out validation set ($N=22,500$) using dynamic class imbalance weighting.

### Validation Leaderboard (Optuna-Tuned, 50 Trials)

| Model | ROC-AUC | PR-AUC | Brier Score | Selection Status |
|---|---|---|---|---|
| **LightGBM (Tuned)** | **0.8731** | **0.4149** | **0.1417** | **Selected for Production** |
| XGBoost (Tuned) | 0.8725 | 0.4137 | 0.1396 | Benchmark |
| Logistic Regression | 0.8678 | 0.3981 | 0.1442 | Baseline |

### Isotonic Probability Calibration (Held-Out Test Set)

Raw gradient-boosting scores produce uncalibrated probabilities. Applying Isotonic Regression trained on validation predictions yielded significant calibration improvements on the test set ($N=22,500$):

- **Raw Model Brier Score**: `0.1421`
- **Calibrated Brier Score**: **`0.0487`** (*~65.7% error reduction*)
- **Brier Skill Score (BSS)**: **`0.2190`**

## Explainability (SHAP)

### Why SHAP is Essential in Credit Risk
SHAP (SHapley Additive exPlanations) grounds model decisions in cooperative game theory. In credit risk, SHAP fulfills three critical requirements:
1. **Regulatory Compliance (Adverse Action Notices)**: Under laws such as the US Equal Credit Opportunity Act (ECOA) and FCRA, lenders are legally mandated to disclose the top specific financial reasons why an applicant was denied credit or given higher rates.
2. **Model Risk Governance (SR 11-7 / Basel III)**: Provides transparent validation that tree models rely on intuitive financial logic rather than spurious artifacts.
3. **Additive Credit Attribution**: Quantifies exact feature-level probability shifts for each borrower.

#### Global Feature Impact (LightGBM)

| Rank | Feature | Mean \|SHAP\| | Impact Description |
|---|---|---|---|
| **1** | `RevolvingUtilizationOfUnsecuredLines` | **0.6511** | Credit card utilization ratio (Primary driver) |
| **2** | `TotalDelinquencyCount` | **0.2944** | Combined historical delinquency events |
| **3** | `age` | **0.2433** | Borrower age |
| **4** | `HasDelinquency` | **0.2098** | Binary indicator of prior late payments |
| **5** | `NumberOfOpenCreditLinesAndLoans` | **0.1120** | Total open credit accounts |

## Tests

```bash
uv run pytest
```
