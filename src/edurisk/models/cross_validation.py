"""
Cross-validation utilities for evaluating student dropout models.
"""

import pandas as pd
from sklearn.base import clone

from edurisk.models.evaluation import (
    OUTREACH_CAPACITY,
    evaluate_classification,
    evaluate_outreach,
)


def evaluate_cv_model(
    name,
    pipeline,
    X,
    y,
    folds,
    outreach_capacity=OUTREACH_CAPACITY,
):
    """
    Evaluate a model pipeline across predefined cross-validation folds.

    Returns a DataFrame containing classification and outreach
    metrics for each evaluation fold.
    """
    rows = []

    for fold, (fit_idx, check_idx) in enumerate(folds, start=1):
        # Create a fresh, unfitted pipeline
        model = clone(pipeline)

        # Fit the pipeline on the training fold
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx])

        # Extract the evaluation fold
        X_check = X.iloc[check_idx]
        y_check = y.iloc[check_idx]

        # Generate predictions and dropout probabilities
        predictions = model.predict(X_check)
        scores = model.predict_proba(X_check)[:, 1]

        # Calculate classification metrics
        classification = evaluate_classification(
            y_check,
            predictions,
            scores,
        )

        # Calculate business metrics
        outreach = evaluate_outreach(
            y_check,
            scores,
            outreach_capacity,
        )

        rows.append(
            {
                "Model": name,
                "Fold": fold,
                "Accuracy": classification["Accuracy"],
                "ROC-AUC": classification["ROC-AUC"],
                "Average Precision": classification["Average Precision"],
                "Recall@20%": outreach["Recall@K"],
                "Precision@20%": outreach["Precision@K"],
                "Lift@20%": outreach["Lift@K"],
                "Selected": outreach["Students Selected"],
                "Identified": outreach["Dropouts Identified"],
            }
        )

    return pd.DataFrame(rows)
