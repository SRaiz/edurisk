"""
Try different settings on the same training folds I used for the original models.
"""

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from edurisk.models.cross_validation import evaluate_cv_model
from edurisk.models.evaluation import OUTREACH_CAPACITY, TARGET_RECALL

PARAM_GRIDS = {
    "Logistic Regression": {"classifier__alpha": [0.1, 1.0, 10.0, 100.0]},
    "Random Forest": {
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_leaf": [1, 5, 15],
    },
    "XGBoost": {
        "classifier__max_depth": [2, 3, 4],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
    },
}


def tune_model(name, pipeline, X, y, folds, param_grid):
    """
    Rank settings by mean Recall@20% and keep the individual results for each fold.

    Return the ranking, the fold scores and an unfitted copy of the selected pipeline.

    Include the original settings once. Break exact recall ties by preferring
    the original settings, then higher average precision, then grid order.
    """
    if OUTREACH_CAPACITY != 0.20:
        raise ValueError("This experiment uses the project's 20% outreach metrics.")
    if not X.index.equals(y.index):
        raise ValueError("Feature and target indices must match.")

    folds = list(folds)
    if len(folds) < 2:
        raise ValueError("Provide at least two folds.")

    original = {key: pipeline.get_params()[key] for key in param_grid}
    # I want the original result in the comparison even if the grid doesn't include it.
    candidates = [original] + [p for p in ParameterGrid(param_grid) if p != original]
    rows = []
    details = []

    for number, params in enumerate(candidates):
        candidate = clone(pipeline).set_params(**params)
        scores = evaluate_cv_model(name, candidate, X, y, folds)
        details.append(scores.assign(Candidate=number))
        recall = scores["Recall@20%"]
        rows.append(
            {
                "Model": name,
                "Candidate": number,
                "Original": number == 0,
                "Parameters": params,
                "Mean Recall@20%": recall.mean(),
                "Recall SD (pp)": recall.std() * 100,
                "Mean Average Precision": scores["Average Precision"].mean(),
                "Folds meeting target": int((recall >= TARGET_RECALL).sum()),
            }
        )

    # Two scores can look identical in the notebook after rounding. Sort the full values.
    ranked = pd.DataFrame(rows).sort_values(
        ["Mean Recall@20%", "Original", "Mean Average Precision", "Candidate"],
        ascending=[False, False, False, True],
        ignore_index=True,
    )
    # I'll fit this version on the full training set when I compare it with the original.
    selected = clone(pipeline).set_params(**ranked.at[0, "Parameters"])
    return ranked, pd.concat(details, ignore_index=True), selected
