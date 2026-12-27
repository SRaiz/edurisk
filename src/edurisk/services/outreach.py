"""
Rank a scored group for outreach without needing to know the actual outcomes.
"""

import pandas as pd

from edurisk.models.evaluation import calculate_available_slots, rank_students_by_risk


def rank_for_outreach(predictions: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """
    Rank everyone in this batch and flag the students within the available places.

    The predicted class can be 0 even for the student with the highest score.
    I therefore keep both classes in the ranking.
    """
    slots = calculate_available_slots(len(predictions), capacity)

    # Reuse the tie-breaking rule from Notebook 04. It returns row positions,
    # so I use iloc to move each score and its student ID together.
    positions = rank_students_by_risk(predictions["dropout_score"])
    ranked = predictions.iloc[positions].copy()
    ranked["risk_rank"] = range(1, len(ranked) + 1)
    ranked["selected_for_outreach"] = ranked["risk_rank"] <= slots
    return ranked
