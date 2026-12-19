"""Empirical Expected Returns (Mu) Estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

import sklearn.utils.validation as skv

from skfolio.moments._empirical import _RollingWindow
from skfolio.moments.expected_returns._base import BaseMu
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.tools import _validate_positive_integer, apply_window_size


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

    n_samples_seen_: int
    n_observations_: int
    _mean: FloatArray
    _origin: FloatArray
    _window_size: int | None
    _window: _RollingWindow | None

    def __init__(self, window_size: int | None = None) -> None:
        self.window_size = window_size

    def fit(self, X: ArrayLike, y: None = None) -> EmpiricalMu:
        """Fit the Mu Empirical estimator model.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : EmpiricalMu
            Fitted estimator.
        """
        if hasattr(self, "n_samples_seen_"):
            del self.n_samples_seen_
        return self.partial_fit(X, y)

    def partial_fit(self, X: ArrayLike, y: None = None) -> EmpiricalMu:
        """Update the historical mean with a row or a block of new observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Finite returns. Pass one observation as a two-dimensional, one-row
            array. Rows must be new observations in chronological order.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : EmpiricalMu
            Updated estimator.
        """
        first_call = not hasattr(self, "n_samples_seen_")
        if not first_call and self.window_size != self._window_size:
            raise ValueError(
                "Changing window_size requires calling fit to reset state."
            )
        X = skv.validate_data(self, X, reset=first_call, dtype=float)
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
        retained = apply_window_size(X, window_size=self.window_size)
        if first_call:
            self._window_size = self.window_size
            self._window = (
                None
                if self.window_size is None
                else _RollingWindow(self.window_size, X.shape[1])
            )
            self.n_samples_seen_ = 0
            self.n_observations_ = 0

        if first_call or (self.window_size is not None and len(X) >= self.window_size):
            # Shift before averaging to avoid losing small variations on large levels.
            self._origin = retained[0].copy()
            self._mean = (retained - self._origin).mean(axis=0)
            self.n_observations_ = len(retained)
        else:
            count = self.n_observations_
            mean = self._mean
            if self._window is not None:
                expired = self._window.expired(len(X))
                if len(expired):
                    remaining = count - len(expired)
                    removed_mean = (expired - self._origin).mean(axis=0)
                    mean = mean + (mean - removed_mean) * (len(expired) / remaining)
                    count = remaining
            incoming_mean = (X - self._origin).mean(axis=0)
            self._mean = mean + (incoming_mean - mean) * (len(X) / (count + len(X)))
            self.n_observations_ = count + len(X)

        if self._window is not None:
            self._window.append(X)
        self.n_samples_seen_ += len(X)
        self.mu_ = self._origin + self._mean
        return self
