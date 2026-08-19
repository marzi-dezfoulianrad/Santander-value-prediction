# Santander Value Prediction

My solution to Kaggle's [Santander Value Prediction Challenge](https://www.kaggle.com/competitions/santander-value-prediction-challenge). The goal is to estimate a customer's transaction value from thousands of anonymized numeric features.

[Open the interactive dashboard](https://marzi-dezfoulianrad.github.io/Santander-value-prediction/)

## The data

This is a small-row, wide-column regression problem with an unusually sparse feature matrix.

| Item | Value |
| --- | ---: |
| Training rows | 4,459 |
| Test rows | 49,342 |
| Raw features | 4,991 |
| Zero values in the feature matrix | 96.85% |
| Constant raw features | 256 |
| Training target range | 30,000–40,000,000 |

The feature names do not carry domain meaning, so the analysis focuses on their distributions, sparsity, stability across folds, and the information contained in each row as a whole.

## Approach

The target is modeled as `log1p(target)` and converted back with `expm1`. This reduces the effect of the long right tail and matches the competition metric.

The notebook covers:

- Data-quality and sparsity checks
- Fold-safe removal of constant and near-constant features
- Linear, regularized, tree-based, and boosting baselines
- Univariate feature selection at several feature budgets
- Row-level statistics such as non-zero count, sum, maximum, and non-zero mean
- LightGBM parameter search
- Out-of-fold prediction analysis and log-space ensembling
- Batched test prediction and submission validation

## Model results

| Model | Selected OOF log RMSE |
| --- | ---: |
| Fold-median baseline | 1.7566 |
| Extra Trees | 1.5078 |
| XGBoost | 1.4794 |
| Random Forest | 1.4569 |
| LightGBM | 1.4482 |
| LightGBM with KBest 500 | 1.4356 |
| LightGBM with row statistics | 1.3581 |
| Tuned LightGBM with row statistics | 1.3432 |
| Final blend | **1.3416** |

The final prediction is an 89%/11% log-space blend of a tuned LightGBM model with row statistics and a LightGBM model trained on the best 500 selected features.

These are model-selection cross-validation scores. The same five folds were used to compare candidates, tune LightGBM, and select ensemble weights, so `1.3416` is not an independent estimate of generalization performance. The notebook retains the score because it is the decision criterion used to build the submission, not because it is an unbiased benchmark.

## Dashboard

The dashboard is a self-contained HTML file. It includes:

- Raw and log-transformed target distributions
- Feature and row-level sparsity diagnostics
- Strongest individual feature signals
- Interactive feature-versus-target exploration
- Model progression and ensemble composition
- Searchable predictions for all 49,342 test customers
- Submission distribution, extremes, and integrity checks

Open `dashboard.html` locally or rebuild it after updating the project artifacts:

```bash
python scripts/build_dashboard.py
```

## Reproducing the project

Install the Python dependencies:

```bash
python -m pip install -r requirements.lock
```

The recorded environment uses Python 3.11.15. `requirements.lock` fixes the complete dependency graph; `requirements.txt` lists the direct project dependencies. Package versions, source-data checksums, and the submission checksum are recorded in `reports/reproducibility.json`.

On macOS, the LightGBM wheel also requires the OpenMP runtime:

```bash
brew install libomp
```

Download the competition files from Kaggle and extract them into `data/`:

```bash
kaggle competitions download -c santander-value-prediction-challenge
unzip santander-value-prediction-challenge.zip -d data
```

Run `santander.ipynb` from top to bottom to reproduce the analysis, final submission, and audit report. The raw competition files are excluded from this repository because the test file is close to 1 GB.

Validate the committed submission, audit, reproducibility manifest, and dashboard payload:

```bash
python scripts/verify_artifacts.py
python -m unittest discover -s tests -v
```

## Repository structure

| Path | Description |
| --- | --- |
| `santander.ipynb` | Analysis, preprocessing, modeling, tuning, and ensembling |
| `dashboard.html` | Interactive project dashboard |
| `scripts/build_dashboard.py` | Rebuilds the dashboard from the project artifacts |
| `requirements.lock` | Fully resolved Python environment |
| `submissions/` | Final Kaggle submission |
| `reports/` | Submission checksum, schema, timing, and model audit |
| `tests/` | Fast artifact-validation tests |
| `data/` | Local location for Kaggle competition files |
