"""Admission-time features for the dropout prediction experiment."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from edurisk.config import settings
from edurisk.data.splitting import ENCODED_TARGET_COLUMN, ROW_ID_COLUMN

ADMISSION_FEATURES = [
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Admission grade",
]
CATEGORICAL_FEATURES = [
    "Application mode",
    "Course",
    "Previous qualification",
]

NUMERICAL_FEATURES = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
]

BINARY_FEATURES = [
    "Daytime/evening attendance",
]


def load_development_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the saved training and validation rows with their original identifiers."""

    def read_split(path):
        return pd.read_csv(path, index_col=ROW_ID_COLUMN, dtype={ENCODED_TARGET_COLUMN: "int8"})

    train = read_split(settings.train_data_path)
    validation = read_split(settings.validation_data_path)
    if (
        not train.index.is_unique
        or not validation.index.is_unique
        or not train.index.intersection(validation.index).empty
    ):
        raise ValueError("Training and validation row IDs must be unique and disjoint.")
    return train, validation


def build_preprocessor() -> ColumnTransformer:
    """Create an unfitted transformer for the seven admission inputs."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
