"""Append-only named asset-schema validation for incremental empirical estimators."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn.base as skb
import sklearn.utils.validation as skv

from skfolio.typing import ArrayLike, FloatArray


def _validate_empirical_data(
    estimator: skb.BaseEstimator,
    X: ArrayLike,
    *,
    first_call: bool,
    allow_new_assets: bool,
) -> tuple[FloatArray, bool]:
    """Validate complete schemas; optionally append uniquely named DataFrame columns.

    Call on staged estimator state: sklearn updates feature metadata during
    validation. Existing columns must retain their names and order. Membership
    changes use active masks, not column deletion or positional reassignment.
    """
    expanded = False
    if allow_new_assets:
        if not isinstance(X, pd.DataFrame):
            raise ValueError(
                "allow_new_assets=True requires a pandas DataFrame with named columns."
            )
        if not X.columns.is_unique or not all(
            isinstance(name, str) for name in X.columns
        ):
            raise ValueError("Asset names must be unique strings.")
        if not first_call:
            names = getattr(estimator, "feature_names_in_", None)
            if names is None:
                raise ValueError("Refit with named columns before allowing new assets.")
            if len(X.columns) < len(names) or list(X.columns[: len(names)]) != list(
                names
            ):
                raise ValueError(
                    "Keep all existing asset columns in their original order; append new assets."
                )
            expanded = len(X.columns) > len(names)
    values = skv.validate_data(
        estimator,
        X,
        reset=first_call or expanded,
        dtype=float,
        ensure_all_finite="allow-nan",
    )
    return np.asarray(values), expanded
