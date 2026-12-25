# EduRisk

An end-to-end machine learning system for early student dropout
risk prediction and academic support.

## Project Overview

EduRisk investigates whether information available at student
enrolment can help identify students who may benefit from
additional academic support.

The project focuses on reproducible machine learning,
data leakage prevention, model evaluation, explainability
and responsible deployment.

## Research Question

Given information available at enrolment, can we identify
students at risk of dropping out early enough to support
targeted academic intervention?

## Dataset

Predict Students' Dropout and Academic Success

- Source: UCI Machine Learning Repository
- Observations: 4,424
- Features: 36
- Licence: CC BY 4.0
- DOI: https://doi.org/10.24432/C5MC89

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L.
(2021). Predict Students' Dropout and Academic Success.
UCI Machine Learning Repository.

## Technology Stack

- Python
- Scikit-learn
- XGBoost
- Pydantic
- FastAPI
- FastMCP
- Pytest
- Ruff

## Development Setup

### macOS Prerequisites

XGBoost requires the OpenMP runtime on macOS.

Install it using Homebrew:

```bash
brew install libomp
```

```bash
uv sync
```

## Running the experiments

From the repository root, prepare the saved splits and start JupyterLab.

```bash
uv run python -m edurisk.data.splitting
uv run jupyter lab
```

The first run downloads the UCI data if needed. The split command reuses
existing splits. Run each notebook with the project Python environment.

1. [Data understanding and EDA](notebooks/01_data_understanding_and_eda.ipynb) documents the data audit and split decisions.
2. [Preprocessing and baselines](notebooks/02_preprocessing_and_baseline.ipynb) explains the seven admission inputs, majority classifier and expected random outreach results.
3. [Model training and comparison](notebooks/03_model_training_and_comparison.ipynb) fits Logistic Regression, Random Forest and XGBoost and writes validation tables to `reports/metrics/`.

Once the splits exist, notebooks 02 and 03 run independently in fresh kernels.
Both use the same admission columns and evaluation functions in `src/edurisk/`.
The test split stays reserved for final evaluation.

The validation experiment ranks students by risk and selects at most 20%
of the cohort. The primary metric is the fraction of recorded dropout cases
in that shortlist. The 35% recall target and outreach budget are project
assumptions. The data cannot establish how many dropouts outreach would prevent.

Run `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`
to check the Python package and tests.

## Responsible Use

This project is intended for educational research and
academic support. Predictions should not be used to
restrict educational opportunities or automate adverse
decisions about students.

## Licence

The source code is distributed under the MIT Licence.
The dataset is separately licensed under CC BY 4.0.
