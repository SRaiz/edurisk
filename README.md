# EduRisk

## Why I started EduRisk

Let's say a university has 1,000 students and can reach out to only 200 of them.
If I had to give the university a list of those 200 students, how would I decide
whom to include?

I wanted to see how much I could tell from the information available when a
student enrols. If I use their first semester grades, I would already have
to wait a semester before I could make that list. That's why I started with
seven admission details and kept the semester results out of the models.

## Research question

Can I identify at least 35% of the students who dropped out if I can only
select 20% of the students for outreach?

I chose these two percentages for the [project proposal](docs/project_proposal.md).
They are assumptions for this experiment. The dataset doesn't tell me how many
students the university could contact or what happened after any intervention.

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

## Tools I'm using and what I plan to add

- Python
- Scikit-learn
- XGBoost
- Pydantic
- FastAPI for the planned REST API
- FastMCP for the planned MCP server
- Pytest
- Ruff

## Development Setup

### macOS Prerequisites

XGBoost requires the OpenMP runtime on macOS.

You can install it using Homebrew.

```bash
brew install libomp
```

### Installing the project dependencies

Run this from the project folder.

```bash
uv sync
```

## Running the experiments

From the repository root, prepare the saved splits and start JupyterLab.

```bash
uv run python -m edurisk.data.splitting
uv run jupyter lab
```

The first time you run the split command, it downloads the data from UCI if
needed and creates three CSV files. If the splits already exist, the command
reuses them. That way I can come back to a prediction later and find the
same student using the original row ID.

### How I have organised the notebooks

1. [Data understanding and EDA](notebooks/01_data_understanding_and_eda.ipynb).
   I went through the 36 features, checked which ones I could use at admission
   and looked at students who had the same admission details but different outcomes.
2. [Preprocessing and baselines](notebooks/02_preprocessing_and_baseline.ipynb).
   I checked what accuracy I could get by predicting the same outcome for everyone.
   I also calculated how many dropout cases I would expect to find by picking
   students at random.
3. [Model training and comparison](notebooks/03_model_training_and_comparison.ipynb).
   I compared Logistic Regression, Random Forest and XGBoost, checked for
   overfitting and tried different settings using five training folds.
   The comparison tables are in `reports/metrics/`.

Use the project Python environment for each notebook. Once the splits exist,
you can run Notebook 02 or 03 in a fresh kernel. I kept the feature definitions,
preprocessing and evaluation functions in `src/edurisk/` so that both notebooks
use the same calculations.

### What the outreach target means in this dataset

There are 664 students in my validation set and 214 of them dropped out.
Rounding down gives me 132 places. I would expect to identify about 43 dropout
cases by picking 132 students at random. To meet my 35% recall target, I need
at least 75 of the 214 cases on my list.

Tuned Random Forest identified 82 cases on this split. It reached my target in
only two of the five cross-validation folds, so I still want to look at the
students it missed and compare it with Tuned XGBoost. I've kept the test set
aside for the final evaluation.

### Running the checks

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
