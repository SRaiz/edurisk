"""
Compare models on the same groups of students across folds.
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
    Fit on one part of the training data and score the students left out in each fold.

    Returns a DataFrame containing classification and outreach
    metrics for each evaluation fold.
    """
    rows = []

    for fold, (fit_idx, check_idx) in enumerate(folds, start=1):
        # Start again for each fold. Even the encoder and scaler need to learn from this fold only.
        model = clone(pipeline)

        # The splitter gives me row positions. The index still contains the original row IDs.
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx])

        # These students were left out when I fitted the pipeline above.
        X_check = X.iloc[check_idx]
        y_check = y.iloc[check_idx]

        # I need the classes for accuracy and the dropout scores to decide whom to contact first.
        predictions = model.predict(X_check)
        scores = model.predict_proba(X_check)[:, 1]

        # How well did I predict the outcomes for this whole group?
        classification = evaluate_classification(
            y_check,
            predictions,
            scores,
        )

        # How many dropout cases did I find within the places available for this group?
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
