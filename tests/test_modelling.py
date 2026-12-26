"""Check the inputs to each pipeline and how I count the students selected for outreach."""

import numpy as np
import pandas as pd
import pytest

from edurisk.features.preprocessing import ADMISSION_FEATURES, load_development_data
from edurisk.models.evaluation import (
    evaluate_classification,
    evaluate_outreach,
    random_outreach_baseline,
)
from edurisk.models.training import build_model_pipelines


def test_preprocessing_is_independent_and_handles_unseen_courses():
    frame = pd.DataFrame(
        [[1, 1, 171, 1, 1, 120, 130], [2, 2, 9147, 0, 1, 140, 150]],
        columns=ADMISSION_FEATURES,
    )
    frame["Dropout"] = [0, 1]
    pipelines = build_model_pipelines()
    transformers = [model.named_steps["preprocessor"] for model in pipelines.values()]
    assert len({id(t) for t in transformers}) == 3
    prep = transformers[0].fit(frame)
    assert "Dropout" not in prep.get_feature_names_out()
    unseen = frame.assign(Course=9999, Dropout=1)
    assert prep.transform(unseen).shape == prep.transform(frame).shape
    np.testing.assert_array_equal(
        prep.transform(frame), prep.transform(frame.drop(columns="Dropout"))
    )


def test_overlapping_split_ids_are_rejected(monkeypatch, tmp_path):
    from edurisk.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.splits_dir.mkdir(parents=True)
    for path in (settings.train_data_path, settings.validation_data_path):
        path.write_text("row_id,Dropout\n7,1\n")
    with pytest.raises(ValueError, match="disjoint"):
        load_development_data()


def test_outreach_and_random_expectation():
    labels = [1, 0, 0, 1, 0]
    scores = [0.7, 0.8, 0.2, 0.1, 0.3]
    actual = evaluate_outreach(labels, scores, 0.5)
    assert actual["Students Selected"] == 2
    assert actual["Dropouts Identified"] == actual["Dropouts Missed"] == 1
    assert actual["Recall@K"] == actual["Precision@K"] == 0.5
    assert actual["Lift@K"] == 1.25
    expected = random_outreach_baseline(labels, 0.5)
    assert expected["Dropouts Identified"] == pytest.approx(0.8)
    assert expected["Recall@K"] == pytest.approx(0.4)
    assert expected["Lift@K"] == 1


def test_seeded_ties_and_dummy_classification():
    labels = [1, 0, 0, 1, 0]
    scores = np.zeros(5)
    assert evaluate_outreach(labels, scores, random_state=7) == evaluate_outreach(
        labels, scores, random_state=7
    )
    metrics = evaluate_classification(labels, scores, scores)
    assert metrics["Recall"] == 0
    assert metrics["ROC-AUC"] == 0.5
    assert metrics["Average Precision"] == pytest.approx(0.4)


@pytest.mark.parametrize("scores", [[0.1], [0.1, np.nan], [np.inf, 0]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        evaluate_outreach([0, 1], scores, 0.5)
