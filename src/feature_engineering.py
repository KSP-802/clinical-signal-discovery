"""
Feature engineering utilities.

Principles used:
- Keep feature engineering deterministic and documented
- Avoid leaking label information (fit transforms only on train)
- Provide a scientist-readable feature map
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class FeatureSpec:
    target_col: str = "response"
    id_col: str = "patient_id"
    categorical_cols: Tuple[str, ...] = ("sex", "treatment_arm")


def infer_numeric_columns(df: pd.DataFrame, spec: FeatureSpec) -> List[str]:
    exclude = {spec.id_col, spec.target_col, *spec.categorical_cols}
    return [c for c in df.columns if c not in exclude and df[c].dtype.kind in "if"]


def build_preprocessor(df_with_target: pd.DataFrame, spec: FeatureSpec) -> ColumnTransformer:
    """
    Builds a preprocessing pipeline:
    - numeric: median impute + standardize
    - categorical: most-frequent impute + one-hot
    IMPORTANT: fit only on training data to avoid leakage.
    """
    num_cols = infer_numeric_columns(df_with_target, spec)
    cat_cols = list(spec.categorical_cols)

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def split_xy(df: pd.DataFrame, spec: FeatureSpec) -> Tuple[pd.DataFrame, np.ndarray]:
    X = df.drop(columns=[spec.target_col])
    y = df[spec.target_col].astype(int).to_numpy()
    return X, y
