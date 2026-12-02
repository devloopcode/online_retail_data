"""The scikit-learn preprocessing pipeline.

Order inside the ColumnTransformer:
  1. "was missing" flags (computed on the ORIGINAL values, before anything is filled)
  2. numeric: fill with the median -> log1p -> standard scaling
  3. categorical: fill with the most frequent value -> one-hot (rare countries grouped)
Columns not listed are dropped on purpose (remainder="drop").
Everything is fitted on the training data only, because it lives inside the model Pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MIN_COUNTRY_COUNT = 20  # countries with fewer training customers are grouped as "infrequent"


def safe_log1p(x):
    """log(1 + x), with negatives clipped to 0 first (all our features are >= 0 anyway)."""
    return np.log1p(np.clip(x, 0, None))


def column_lists(X: pd.DataFrame):
    """Build the column lists from X itself (never from the full df with the target)."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    missing_cols = [c for c in num_cols if X[c].isna().any()]
    return num_cols, cat_cols, missing_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols, cat_cols, missing_cols = column_lists(X)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_COUNTRY_COUNT, sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("was_missing", MissingIndicator(features="all"), missing_cols),
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",  # on purpose: an unexpected extra column (e.g. an ID) never sneaks in
    )


def expected_n_features(X: pd.DataFrame) -> int:
    """What the preprocessor's output width SHOULD be, computed independently."""
    num_cols, cat_cols, missing_cols = column_lists(X)
    n_cat = 0
    for c in cat_cols:
        counts = X[c].value_counts()
        n_cat += int((counts >= MIN_COUNTRY_COUNT).sum()) + int((counts < MIN_COUNTRY_COUNT).any())
    return len(missing_cols) + len(num_cols) + n_cat


def make_model(regressor, X: pd.DataFrame, log_target: bool = False):
    """Preprocessor + regressor in one Pipeline; optionally learn on log1p(target)."""
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", regressor)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def param_prefix(log_target: bool) -> str:
    """Hyperparameter names differ when the pipeline is wrapped in a TransformedTargetRegressor."""
    return "regressor__model__" if log_target else "model__"
