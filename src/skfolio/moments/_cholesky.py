"""Rank-one Cholesky modifications for incremental empirical moments."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np

from skfolio.typing import FloatArray


def _cholesky_modify(
    factor: FloatArray, vector: FloatArray, *, subtract: bool = False
) -> FloatArray:
    """Return the lower factor of ``L L.T +/- x x.T`` without changing inputs.

    Reject numerically singular downdates so callers can rebuild from moments.
    The update uses circular rotations; the downdate uses hyperbolic rotations.
    """
    result = factor.copy()
    x = vector.copy()
    for k in range(len(x)):
        diagonal = result[k, k]
        if not np.isfinite(diagonal) or diagonal <= 0:
            raise np.linalg.LinAlgError("Invalid Cholesky diagonal")
        ratio = x[k] / diagonal
        if subtract:
            if not np.isfinite(ratio) or abs(ratio) >= 1 - 32 * np.finfo(float).eps:
                raise np.linalg.LinAlgError("Unstable Cholesky downdate")
            c = np.sqrt((1 - ratio) * (1 + ratio))
            updated = diagonal * c
        else:
            updated = np.hypot(diagonal, x[k])
            c = updated / diagonal
        result[k, k] = updated
        sign = -1 if subtract else 1
        result[k + 1 :, k] = (result[k + 1 :, k] + sign * ratio * x[k + 1 :]) / c
        x[k + 1 :] = c * x[k + 1 :] - ratio * result[k + 1 :, k]
    if not np.isfinite(result).all():
        raise np.linalg.LinAlgError("Nonfinite Cholesky modification")
    return result


def _try_cholesky(matrix: FloatArray) -> FloatArray | None:
    """Return an exact factor, or None for warmup, singular or indefinite moments."""
    if not np.isfinite(matrix).all():
        return None
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
