"""Empirical Expected Returns (Mu) Estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

import copy
from typing import ClassVar

import numpy as np
import sklearn.utils as sku
import sklearn.utils.metadata_routing as skm

from skfolio.moments._empirical import (
    _EmpiricalSummary,
    _RollingWindow,
    _advance_summary,
)
from skfolio.moments._empirical_missing import _MaskedSummary, _advance_masked
from skfolio.moments._empirical_validation import _validate_empirical_data
from skfolio.moments.expected_returns._base import BaseMu
from skfolio.typing import ArrayLike
from skfolio.utils.tools import (
    _validate_mask,
    _validate_positive_integer,
    _validate_sample_weight,
)


class EmpiricalMu(BaseMu):
    """Empirical Expected Returns (Mu) estimator.

    Estimates the expected returns with the historical mean. ``fit`` resets the
    estimate; ``partial_fit`` continues it with new observations. Both methods
    accept NaN returns in a fixed asset order; infinities are rejected.

    Parameters
    ----------
    window_size : int, optional
        Window size. The model is fitted on the last `window_size` observations.
        The default (`None`) is to use all observations seen since the last reset.
        With ``partial_fit``, old observations leave the window as new ones arrive.
        Changing this parameter requires a new call to ``fit``.

    allow_new_assets : bool, default=False
        Allow new uniquely named DataFrame columns to be appended during updates.
        Existing columns must remain present in their original order. New assets
        have no historical observations and warm up independently. Arrays keep a
        fixed schema; use `active_mask` for entries/exits within known columns.

    Attributes
    ----------
    mu_ : ndarray of shape (n_assets,)
        Estimated expected returns of the assets.

    n_samples_seen_ : int
        Total number of observations processed since the last reset.

    n_observations_ : int
        Number of retained rows, including missing and zero-weight rows.
        Per-asset and per-pair effective sample sizes can be smaller.

    n_features_in_ : int
        Current number of assets, including appended names when enabled.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Current asset names. Defined only when `X`
        has assets names that are all strings.
    """

    __metadata_request__fit: ClassVar[dict[str, str | bool]] = {
        "sample_weight": skm.WARN,
        "active_mask": False,
    }
    __metadata_request__partial_fit: ClassVar[dict[str, str | bool]] = {
        "sample_weight": skm.WARN,
        "active_mask": False,
    }
    n_samples_seen_: int
    n_observations_: int
    _summary: _EmpiricalSummary | None
    _masked_summary: _MaskedSummary | None
    _window_size: int | None
    _window: _RollingWindow | None
    _since_refresh: int

    def __init__(
        self, window_size: int | None = None, allow_new_assets: bool = False
    ) -> None:
        self.window_size = window_size
        self.allow_new_assets = allow_new_assets

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
        *,
        active_mask: ArrayLike | None = None,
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

        active_mask : array-like of shape (n_observations, n_assets), optional
            Structural membership. Request it explicitly when using metadata routing;
            masks must refer to the same asset columns as this estimator.
            False clears the asset's accumulated history. Returning assets warm up
            again. NaN with True skips that observation without declaring an exit.

        Returns
        -------
        self : EmpiricalMu
            Fitted estimator.
        """
        return self._update(
            X, sample_weight=sample_weight, active_mask=active_mask, reset=True
        )

    def partial_fit(
        self,
        X: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
        *,
        active_mask: ArrayLike | None = None,
    ) -> EmpiricalMu:
        """Update the historical mean with a row or a block of new observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Returns, allowing NaN. Pass one observation as a two-dimensional, one-row
            array. Rows must be new observations in chronological order.

        y : Ignored
            Not used, present for API consistency by convention.

        sample_weight : array-like of shape (n_observations,), optional
            Finite nonnegative observation weights; None means one per row.
            Streaming calls must use a consistent weight scale across blocks.
            Weights are not normalized separately within each incoming block.
            Configure ``set_fit_request(sample_weight=True)`` or the corresponding
            partial-fit request to route weights through a parent estimator.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Structural membership. Request it explicitly when using metadata routing;
            masks must refer to the same asset columns as this estimator.
            False clears the asset's accumulated history. Returning assets warm up
            again. NaN with True skips that observation without declaring an exit.

        Returns
        -------
        self : EmpiricalMu
            Updated estimator.
        """
        return self._update(
            X, sample_weight=sample_weight, active_mask=active_mask, reset=False
        )

    def _update(
        self,
        X: ArrayLike,
        *,
        sample_weight: ArrayLike | None,
        active_mask: ArrayLike | None,
        reset: bool,
    ) -> EmpiricalMu:
        """Validate on staged state so invalid schema changes leave the model intact."""
        staged = copy.copy(self)
        staged._update_state(
            X, sample_weight=sample_weight, active_mask=active_mask, reset=reset
        )
        self.__dict__ = staged.__dict__
        return self

    def _update_state(
        self,
        X: ArrayLike,
        *,
        sample_weight: ArrayLike | None,
        active_mask: ArrayLike | None,
        reset: bool,
    ) -> EmpiricalMu:
        """Prepare then commit an expanding or rolling weighted mean update."""
        first_call = reset or not hasattr(self, "n_samples_seen_")
        if not first_call and self.window_size != self._window_size:
            raise ValueError(
                "Changing window_size requires calling fit to reset state."
            )
        X, expanded = _validate_empirical_data(
            self, X, first_call=first_call, allow_new_assets=self.allow_new_assets
        )
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
        weights = (
            None
            if sample_weight is None
            else _validate_sample_weight(sample_weight, n_observations=len(X))
        )
        retained_weights = (
            weights
            if self.window_size is None or weights is None
            else weights[-self.window_size :]
        )
        if reset and retained_weights is not None and not np.any(retained_weights > 0):
            raise ValueError("sample_weight must contain at least one positive weight.")
        mask = _validate_mask(X=X, mask=active_mask, name="active_mask")
        previous_masked = None if first_call else self._masked_summary
        if (
            expanded
            or (mask is not None and not mask.all())
            or np.isnan(X).any()
            or previous_masked is not None
        ):
            return self._update_masked(
                X,
                weights=np.ones(len(X)) if weights is None else weights,
                mask=mask,
                first_call=first_call,
            )
        previous = None if first_call else self._summary
        window = None if first_call else self._window
        if reset and weights is None:
            # Keep the upstream batch reduction; initialize streaming moments at
            # that mean instead of allocating and reducing a centered data copy.
            retained = X if self.window_size is None else X[-self.window_size :]
            location = retained.mean(axis=0)
            n_rows = len(retained)
            state = _EmpiricalSummary(
                origin=location,
                mean=np.zeros_like(location),
                scatter=None,
                mass=float(n_rows),
                squared_mass=float(n_rows),
                scale=1.0,
                n_rows=n_rows,
                n_positive=n_rows,
            )
            since_refresh = 0
        else:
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
        self._masked_summary = None
        self._summary, self._window = state, window
        self._window_size = self.window_size
        self._since_refresh = since_refresh
        self.n_samples_seen_ += len(X)
        self.n_observations_ = state.n_rows
        self.mu_ = (
            state.origin + state.mean if state.mass > 0 else np.full(X.shape[1], np.nan)
        )
        return self

    def _update_masked(
        self,
        X: np.ndarray,
        *,
        weights: np.ndarray,
        mask: np.ndarray | None,
        first_call: bool,
    ) -> EmpiricalMu:
        """Update per-asset/pair statistics with reset-on-exit membership semantics."""
        n_seen = 0 if first_call else self.n_samples_seen_
        window = None if first_call else self._window
        previous = None if first_call else self._masked_summary
        dense = None if first_call else self._summary
        old_width = (
            len(previous.origin)
            if previous is not None
            else (len(dense.origin) if dense is not None else X.shape[1])
        )
        if X.shape[1] > old_width:
            if previous is None and dense is not None:
                previous = _MaskedSummary.from_dense(dense)
            if previous is not None:
                previous = previous.expanded(X.shape[1])
            dense = None
            if window is not None:
                window = window.expanded(X.shape[1])
        state, retained, since_refresh = _advance_masked(
            X,
            weights,
            active_mask=mask,
            previous=previous,
            dense=dense,
            window=window,
            window_size=self.window_size,
            n_seen=n_seen,
            since_refresh=0 if first_call else self._since_refresh,
            covariance=False,
        )
        self.mu_, _ = state.outputs()
        self._window_size = self.window_size
        if first_call and self.window_size is not None:
            window = _RollingWindow(self.window_size, X.shape[1])
        if window is not None:
            window.append(retained, weights)
        self._masked_summary, self._summary = state, None
        self._window, self._since_refresh = window, since_refresh
        self.n_samples_seen_ = n_seen + len(X)
        self.n_observations_ = (
            min(self.n_samples_seen_, self.window_size)
            if self.window_size is not None
            else self.n_samples_seen_
        )
        return self

    def __sklearn_tags__(self) -> sku.Tags:
        """Declare support for missing observations and inactive assets."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
