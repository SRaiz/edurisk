"""Set up the three models I compare using the same seven admission features."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from edurisk.config import settings
from edurisk.features.preprocessing import build_preprocessor


def build_model_pipelines() -> dict[str, Pipeline]:
    """Build a separate pipeline for each model so fitting one leaves the others unchanged."""
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=settings.random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=settings.random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=settings.random_state,
            n_jobs=-1,
        ),
    }
    return {
        name: Pipeline([("preprocessor", build_preprocessor()), ("classifier", model)])
        for name, model in classifiers.items()
    }
