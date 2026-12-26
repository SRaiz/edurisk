"""Prepare the seven details I would have before a student starts attending classes."""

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
# A higher course code doesn't mean a higher grade. Give each category its own column.
CATEGORICAL_FEATURES = [
    "Application mode",
    "Course",
    "Previous qualification",
]

# Application order is a preference, so I want to keep the order of the choices.
NUMERICAL_FEATURES = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
]

BINARY_FEATURES = [
    "Daytime/evening attendance",
]


def load_development_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both splits and check that no original row ID appears in both."""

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
    """Set up the transformations so each training fold can learn its own categories and scales."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
