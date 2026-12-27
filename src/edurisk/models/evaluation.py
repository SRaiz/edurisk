"""Compare the predictions for all students and the list I can actually contact."""

from math import floor

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from edurisk.config import settings

OUTREACH_CAPACITY = 0.20
TARGET_RECALL = 0.35


def evaluate_classification(y_true, y_pred, y_score):
    """Use the predicted classes for accuracy, precision, recall and F1.

    ROC-AUC and Average Precision use the dropout scores so students with the
    same predicted class can still have different places in the ranking.
    """

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "Average Precision": average_precision_score(y_true, y_score),
    }


def rank_students_by_risk(
    y_score,
    random_state=settings.random_state,
):
    """
    Return student row positions from highest to lowest predicted dropout risk.

    If two students have the same score, I don't want their original
    position in the dataset to decide who gets selected for outreach.

    Shuffling the student positions using a fixed random state allows
    me to handle tied scores consistently across experiments.
    """
    y_score = np.asarray(y_score, dtype=float)

    if y_score.ndim != 1:
        raise ValueError("Risk scores must be one-dimensional.")

    if not np.isfinite(y_score).all():
        raise ValueError("Risk scores must be finite.")

    # Let's shuffle the row positions first so students with the same
    # score don't get prioritised based on their order in the dataset
    rng = np.random.default_rng(random_state)

    shuffled_indices = rng.permutation(len(y_score))

    # A stable sort preserves the shuffled order for identical scores
    ranked_indices = shuffled_indices[
        np.argsort(
            -y_score[shuffled_indices],
            kind="stable",
        )
    ]

    return ranked_indices


def evaluate_outreach(
    y_true,
    y_score,
    outreach_capacity=OUTREACH_CAPACITY,
    random_state=settings.random_state,
):
    """
    Count the dropout cases among the students with the highest scores.

    For example, with 664 students and a 20% limit, I can select 132 students.
    Recall compares the cases I found with all dropout cases. Precision compares
    the same count with the 132 students I selected.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("Targets and scores must be one-dimensional.")

    if len(y_true) != len(y_score):
        raise ValueError("Targets and scores must have the same length.")

    if not 0 < outreach_capacity <= 1:
        raise ValueError("Outreach capacity must be between 0 and 1.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Target must contain only binary values.")

    if not np.isfinite(y_score).all():
        raise ValueError("Risk scores must be finite.")

    total_students = len(y_true)
    total_dropouts = y_true.sum()
    available_slots = floor(total_students * outreach_capacity)

    if available_slots == 0 or total_dropouts == 0:
        raise ValueError("Evaluation requires support slots and dropout cases.")

    # If two students have the same score and I have one place left, the order in the CSV
    # shouldn't decide who gets it. Using a seed lets me repeat the same tie break.
    # Use the same ranking logic for model evaluation and student-level analysis
    ranked_indices = rank_students_by_risk(
        y_score,
        random_state=random_state,
    )

    # Stop once all the places are filled, even if the next student has the same score.
    selected_indices = ranked_indices[:available_slots]

    # Now I can check the actual outcomes of the students who made the list.
    identified_dropouts = int(y_true[selected_indices].sum())
    missed_dropouts = int(total_dropouts - identified_dropouts)

    # The numerator is the same. What changes is the group I am comparing it with.
    recall_at_k = identified_dropouts / total_dropouts
    precision_at_k = identified_dropouts / available_slots
    lift_at_k = precision_at_k / y_true.mean()

    return {
        "Students Selected": available_slots,
        "Dropouts Identified": identified_dropouts,
        "Dropouts Missed": missed_dropouts,
        "Recall@K": recall_at_k,
        "Precision@K": precision_at_k,
        "Lift@K": lift_at_k,
    }


def random_outreach_baseline(y_true, outreach_capacity=OUTREACH_CAPACITY):
    """Work out the average number of cases I would find by picking students at random."""
    labels = np.asarray(y_true)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected one-dimensional binary labels.")
    if not 0 < outreach_capacity <= 1:
        raise ValueError("Outreach capacity must be between 0 and 1.")
    slots = floor(len(labels) * outreach_capacity)
    if not slots or not labels.sum():
        raise ValueError("Evaluation requires support slots and dropout cases.")
    expected = slots * labels.mean()
    return {
        "Students Selected": slots,
        "Dropouts Identified": expected,
        "Dropouts Missed": labels.sum() - expected,
        "Recall@K": expected / labels.sum(),
        "Precision@K": expected / slots,
        "Lift@K": 1.0,
    }
