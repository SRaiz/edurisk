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

## Project Status

Under development.

## Responsible Use

This project is intended for educational research and
academic support. Predictions should not be used to
restrict educational opportunities or automate adverse
decisions about students.

## Licence

The source code is distributed under the MIT Licence.
The dataset is separately licensed under CC BY 4.0.