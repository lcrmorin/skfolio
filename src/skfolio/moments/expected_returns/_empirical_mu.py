"""Empirical Expected Returns (Mu) Estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

from typing import ClassVar

import numpy as np
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv

from skfolio.moments._empirical import (
    _EmpiricalSummary,
    _RollingWindow,
    _advance_summary,
)
from skfolio.moments.expected_returns._base import BaseMu
from skfolio.typing import ArrayLike
from skfolio.utils.tools import _validate_positive_integer, _validate_sample_weight


class EmpiricalMu(BaseMu):
    """Empirical Expected Returns (Mu) estimator.

    Estimates the expected returns with the historical mean. ``fit`` resets the
    estimate; ``partial_fit`` continues it with new observations. Both methods
    require finite returns in a fixed asset order.

    Parameters
    ----------
    window_size : int, optional
        Window size. The model is fitted on the last `window_size` observations.
        The default (`None`) is to use all observations seen since the last reset.
        With ``partial_fit``, old observations leave the window as new ones arrive.
        Changing this parameter requires a new call to ``fit``.

    Attributes
    ----------
    mu_ : ndarray of shape (n_assets,)
        Estimated expected returns of the assets.

    n_samples_seen_ : int
        Total number of observations processed since the last reset.

    n_observations_ : int
        Number of observations currently contributing to the estimate.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of assets seen during `fit`. Defined only when `X`
        has assets names that are all strings.
    """

    __metadata_request__fit: ClassVar[dict[str, str]] = {"sample_weight": skm.WARN}
    __metadata_request__partial_fit: ClassVar[dict[str, str]] = {
        "sample_weight": skm.WARN
    }
    n_samples_seen_: int
    n_observations_: int
    _summary: _EmpiricalSummary
    _window_size: int | None
    _window: _RollingWindow | None
    _since_refresh: int

    def __init__(self, window_size: int | None = None) -> None:
        self.window_size = window_size

    def fit(
        self, X: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> EmpiricalMu:
        """Fit the Mu Empirical estimator model.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        sample_weight : array-like of shape (n_observations,), optional
            Finite nonnegative observation weights; None means one per row.
            Streaming calls must use a consistent weight scale across blocks.
            Weights are not normalized separately within each incoming block.
            Configure ``set_fit_request(sample_weight=True)`` or the corresponding
            partial-fit request to route weights through a parent estimator.

        Returns
        -------
        self : EmpiricalMu
            Fitted estimator.
        """
        return self._update(X, sample_weight=sample_weight, reset=True)

    def partial_fit(
        self, X: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> EmpiricalMu:
        """Update the historical mean with a row or a block of new observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Finite returns. Pass one observation as a two-dimensional, one-row
            array. Rows must be new observations in chronological order.

        y : Ignored
            Not used, present for API consistency by convention.

        sample_weight : array-like of shape (n_observations,), optional
            Finite nonnegative observation weights; None means one per row.
            Streaming calls must use a consistent weight scale across blocks.
            Weights are not normalized separately within each incoming block.
            Configure ``set_fit_request(sample_weight=True)`` or the corresponding
            partial-fit request to route weights through a parent estimator.

        Returns
        -------
        self : EmpiricalMu
            Updated estimator.
        """
        return self._update(X, sample_weight=sample_weight, reset=False)

    def _update(
        self, X: ArrayLike, *, sample_weight: ArrayLike | None, reset: bool
    ) -> EmpiricalMu:
        """Prepare then commit an expanding or rolling weighted mean update."""
        first_call = reset or not hasattr(self, "n_samples_seen_")
        if not first_call and self.window_size != self._window_size:
            raise ValueError(
                "Changing window_size requires calling fit to reset state."
            )
        X = skv.validate_data(self, X, reset=first_call, dtype=float)
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
        weights = (
            np.ones(len(X))
            if sample_weight is None
            else _validate_sample_weight(sample_weight, n_observations=len(X))
        )
        previous = None if first_call else self._summary
        window = None if first_call else self._window
        state, _, since_refresh, _ = _advance_summary(
            X,
            weights,
            previous=previous,
            window=window,
            window_size=self.window_size,
            since_refresh=0 if first_call else self._since_refresh,
            covariance=False,
        )
        if reset and state.mass <= 0:
            raise ValueError("sample_weight must contain at least one positive weight.")
        if first_call:
            self.n_samples_seen_ = 0
            window = (
                None
                if self.window_size is None
                else _RollingWindow(self.window_size, X.shape[1])
            )
        if window is not None:
            window.append(X, weights)
        self._summary, self._window = state, window
        self._window_size = self.window_size
        self._since_refresh = since_refresh
        self.n_samples_seen_ += len(X)
        self.n_observations_ = state.n_rows
        self.mu_ = (
            state.origin + state.mean if state.mass > 0 else np.full(X.shape[1], np.nan)
        )
        return self
