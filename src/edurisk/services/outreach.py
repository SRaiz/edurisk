"""
Rank a scored group for outreach without needing to know the actual outcomes.
"""

from decimal import Decimal
from math import floor

import pandas as pd

from edurisk.models.evaluation import rank_students_by_risk


def rank_for_outreach(predictions: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """
    Rank everyone in this batch and flag the students within the available places.

    The predicted class can be 0 even for the student with the highest score.
    I therefore keep both classes in the ranking.
    """
    if not 0 < capacity <= 1:
        raise ValueError("Outreach capacity must be greater than 0 and at most 1.")

    # Round down to stay within the limit. Decimal keeps a calculation such as
    # 100 students at 29% from losing a place to floating point rounding.
    slots = floor(len(predictions) * Decimal(str(capacity)))

    # Reuse the tie-breaking rule from Notebook 04. It returns row positions,
    # so I use iloc to move each score and its student ID together.
    positions = rank_students_by_risk(predictions["dropout_score"])
    ranked = predictions.iloc[positions].copy()
    ranked["risk_rank"] = range(1, len(ranked) + 1)
    ranked["selected_for_outreach"] = ranked["risk_rank"] <= slots
    return ranked
