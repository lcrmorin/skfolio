"""Empirical Covariance Estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

import copy
import numbers
from typing import ClassVar

import numpy as np
import sklearn.utils as sku
import sklearn.utils.metadata_routing as skm

from skfolio.moments._cholesky import _cholesky_modify, _try_cholesky
from skfolio.moments._empirical import (
    _EmpiricalSummary,
    _RollingWindow,
    _advance_summary,
)
from skfolio.moments._empirical_missing import _MaskedSummary, _advance_masked
from skfolio.moments._empirical_validation import _validate_empirical_data
from skfolio.moments.covariance._base import BaseCovariance
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.tools import (
    _validate_mask,
    _validate_positive_integer,
    _validate_sample_weight,
)


class EmpiricalCovariance(BaseCovariance):
    r"""Empirical Covariance estimator.

    ``fit`` resets the estimate; ``partial_fit`` updates it with weighted or
    unweighted observations. Existing assets keep their order; new named columns
    require opt-in. NaNs are skipped pairwise; infinities are rejected.
    Incremental updates maintain
    centered second moments, independently of any positive-definite repair.

    Parameters
    ----------
    window_size : int, optional
        Window size. The model is fitted on the last `window_size` observations.
        The default (`None`) uses all observations since the last reset.
        With ``partial_fit``, old observations leave the window as new ones arrive.
        Changing this parameter, `ddof` or `assume_centered` requires ``fit``.

    ddof : int, default=1
        Normalization is by `(n_observations - ddof)`.
        Note that `ddof=1` will return the unbiased estimate, and `ddof=0`
        will return the simple average. The default value is `1`.
        With `sample_weight`, the weighted second moment is divided by
        :math:`1 - \text{ddof} \sum_i w_i^2`, where :math:`w_i` are the weights
        rescaled to sum to one. This matches the unweighted result for uniform
        weights. Use `ddof=0` when the weights are probabilities defining the
        return distribution.

    assume_centered : bool, default=False
        If False (default), the data are mean-centered before computing the covariance.
        This is the standard behavior when working with raw returns where the mean is
        not guaranteed to be zero.
        If True, the estimator assumes the input data are already centered. Use this
        when you know the returns have zero mean, such as pre-demeaned data or
        regression residuals.

    nearest : bool, default=True
        If this is set to True, the covariance is replaced by the nearest covariance
        matrix that is positive definite and with a Cholesky decomposition that can be
        computed. The variance is left unchanged.
        A covariance matrix that is not positive definite often occurs in high
        dimensional problems. It can be due to multicollinearity, floating-point
        inaccuracies, or when the number of observations is smaller than the number of
        assets. For more details, see :func:`~skfolio.utils.stats.cov_nearest`.
        The default is `True`.

    higham : bool, default=False
        If this is set to True, the Higham (2002) algorithm is used to find the
        nearest PD covariance, otherwise the eigenvalues are clipped to a threshold
        above zeros (1e-13). The default is `False` and uses the clipping method as the
        Higham algorithm can be slow for large datasets.

    higham_max_iteration : int, default=100
        Maximum number of iterations of the Higham (2002) algorithm.
        The default value is `100`.

    store_cholesky : bool, default=False
        Store and incrementally update a Cholesky factor for scoring, linear
        solves and prior optimization. Disabled by default because rank-one
        modifications can cost more than a batch factorization for small matrices.
        Singular moments, unstable downdates and covariance repair use rebuilds.

    allow_new_assets : bool, default=False
        Allow new uniquely named DataFrame columns to be appended during updates.
        Existing columns must remain present in their original order. New assets
        have no historical observations and warm up independently. Arrays keep a
        fixed schema; use `active_mask` for entries/exits within known columns.

    Attributes
    ----------
    covariance_ : ndarray of shape (n_assets, n_assets)
        Estimated covariance matrix. During incremental warmup it contains NaN:
        enough positive-weight overlapping observations and a positive weighted
        denominator are needed, with at least two observations when centering.
        Missing or inactive assets can remain NaN after batch ``fit`` as well.

    cholesky_ : ndarray of shape (n_assets, n_assets) or None
        Read-only lower factor of `covariance_` when `store_cholesky=True` and
        an exact finite factor is available. None during warmup or otherwise.

    location_ : ndarray of shape (n_assets,)
        Estimated location, i.e. the estimated mean.
        Use for compatibility with scikit-learn Covariance estimators and for
        mahalanobis and score methods.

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

    # Preserve unweighted results in existing metadata-routing pipelines.
    # TODO: Remove WARN after an announced transition to explicit weight requests.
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
    _stream_parameters: tuple[int | None, int, bool]
    _summary: _EmpiricalSummary | None
    _masked_summary: _MaskedSummary | None
    _window: _RollingWindow | None
    _since_refresh: int
    cholesky_: FloatArray | None
    _raw_cholesky: FloatArray | None
    _factor_covariance: FloatArray
    _factor_updates: int
    _factor_rebuilds: int
    _factor_updates_since_rebuild: int

    def __init__(
        self,
        window_size: int | None = None,
        ddof: int = 1,
        assume_centered: bool = False,
        nearest: bool = True,
        higham: bool = False,
        higham_max_iteration: int = 100,
        store_cholesky: bool = False,
        allow_new_assets: bool = False,
    ) -> None:
        super().__init__(
            assume_centered=assume_centered,
            nearest=nearest,
            higham=higham,
            higham_max_iteration=higham_max_iteration,
        )
        self.window_size = window_size
        self.ddof = ddof
        self.store_cholesky = store_cholesky
        self.allow_new_assets = allow_new_assets

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
        *,
        active_mask: ArrayLike | None = None,
    ) -> EmpiricalCovariance:
        """Fit the empirical covariance estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
           Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        sample_weight : array-like of shape (n_observations,), optional
            Relative observation weights. Must be finite and nonnegative, and are
            rescaled to sum to one. When `window_size` is set, the weights of the
            last `window_size` observations are used. If None (default), all
            observations have equal weight.
            With metadata routing enabled, weights routed through a parent are
            ignored with a warning by default. Call
            `set_fit_request(sample_weight=True)` to use them, or `False` to
            ignore them silently.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Structural membership. Request it explicitly when using metadata routing;
            masks must refer to the same asset columns as this estimator.
            False clears the asset's accumulated history. Returning assets warm up
            again. NaN with True skips that observation without declaring an exit.

        Returns
        -------
        self : EmpiricalCovariance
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
    ) -> EmpiricalCovariance:
        """Update covariance with one row or a block of new returns.

        Rows must arrive in chronological order. A fixed window retains the most
        recent observations across calls. Expanding updates store only moments;
        rolling updates also store a bounded observation buffer. The covariance
        is NaN during startup until enough observations are available. A window
        too short to ever leave warmup is rejected.

        Weights retain their relative scale across calls; incoming blocks are
        not normalized independently. An update that fails input
        validation or covariance validation does not consume any observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Returns, allowing NaN. Pass a single observation as a two-dimensional array.

        y : Ignored
            Not used, present for API consistency by convention.

        sample_weight : array-like of shape (n_observations,), optional
            Finite nonnegative weights on the same scale as preceding calls.
            None means one per observation. Zero-weight rows still advance a
            rolling window. All-zero or insufficient-effective-sample windows
            produce NaN until enough positive-weight observations are available.
            Route weights explicitly with ``set_partial_fit_request`` when used
            through a parent estimator.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Structural membership. Request it explicitly when using metadata routing;
            masks must refer to the same asset columns as this estimator.
            False clears the asset's accumulated history. Returning assets warm up
            again. NaN with True skips that observation without declaring an exit.

        Returns
        -------
        self : EmpiricalCovariance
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
    ) -> EmpiricalCovariance:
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
    ) -> EmpiricalCovariance:
        """Prepare weighted moments and factors before committing successful updates."""
        first_call = reset or not hasattr(self, "n_samples_seen_")
        parameters = (self.window_size, self.ddof, self.assume_centered)
        if not first_call and parameters != self._stream_parameters:
            raise ValueError("Changing moment parameters requires fit to reset state.")
        if not isinstance(self.ddof, numbers.Integral) or self.ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {self.ddof}")
        minimum = max(self.ddof + 1, 1 if self.assume_centered else 2)
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
            if not reset and self.window_size < minimum:
                raise ValueError(
                    "window_size is too small to estimate this covariance."
                )
        X, expanded = _validate_empirical_data(
            self, X, first_call=first_call, allow_new_assets=self.allow_new_assets
        )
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
        if reset:
            n_retained = (
                len(X) if self.window_size is None else min(len(X), self.window_size)
            )
            if self.ddof >= n_retained:
                raise ValueError(
                    "ddof must be strictly less than the number of observations"
                )
            if retained_weights is not None:
                normalized = retained_weights / np.max(retained_weights)
                mass = float(normalized.sum())
                correction = (
                    mass - int(self.ddof) * float(normalized @ normalized) / mass
                )
                minimum_positive = 1 if self.assume_centered else 2
                if (
                    correction <= len(normalized) * np.finfo(float).eps * mass
                    or np.count_nonzero(normalized) < minimum_positive
                ):
                    raise ValueError(
                        "sample_weight gives too few effective observations for ddof."
                    )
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
        state, modifications, since_refresh, rebuilt = _advance_summary(
            X,
            weights,
            previous=previous,
            window=window,
            window_size=self.window_size,
            since_refresh=0 if first_call else self._since_refresh,
            covariance=True,
            factors=self.store_cholesky,
            assume_centered=self.assume_centered,
        )
        denominator = (
            state.mass - int(self.ddof) * state.squared_mass / state.mass
            if state.mass > 0
            else 0.0
        )
        estimable = denominator > state.n_rows * np.finfo(float).eps * state.mass
        estimable = estimable and state.n_positive >= (1 if self.assume_centered else 2)
        location = state.origin + state.mean
        if state.scatter is None:
            raise RuntimeError("Covariance estimation requires second moments.")
        raw_moment = state.scatter.copy()
        if self.assume_centered:
            raw_moment += state.mass * np.outer(location, location)
        if estimable or (reset and sample_weight is None and denominator > 0):
            covariance = raw_moment / denominator
        else:
            covariance = np.full((X.shape[1], X.shape[1]), np.nan)
        candidate = self._factor_candidate(
            previous=previous, state=state, modifications=modifications, rebuilt=rebuilt
        )
        self._set_covariance(covariance)
        if first_call:
            self.n_samples_seen_ = 0
            self._factor_updates = self._factor_rebuilds = 0
            self._factor_updates_since_rebuild = 0
            window = (
                None
                if self.window_size is None
                else _RollingWindow(self.window_size, X.shape[1])
            )
        if window is not None:
            window.append(X, weights)
        self._masked_summary = None
        self._summary, self._window = state, window
        self._since_refresh = since_refresh
        self._stream_parameters = parameters
        self.n_samples_seen_ += len(X)
        self.n_observations_ = state.n_rows
        self.location_ = np.zeros(X.shape[1]) if self.assume_centered else location
        if state.mass <= 0:
            self.location_[:] = np.nan
        self._store_factor(
            raw_moment=raw_moment, denominator=denominator, candidate=candidate
        )
        return self

    def _factor_candidate(
        self,
        *,
        previous: _EmpiricalSummary | None,
        state: _EmpiricalSummary,
        modifications: list[tuple[FloatArray, bool]],
        rebuilt: bool,
    ) -> FloatArray | None:
        """Apply centered rank updates, leaving rebuilding to the storage step."""
        candidate = None
        self._candidate_rank_updates = len(modifications)
        if (
            self.store_cholesky
            and not rebuilt
            and previous is not None
            and self._raw_cholesky is not None
            and self._factor_updates_since_rebuild + len(modifications) < 256
        ):
            candidate = self._raw_cholesky * np.sqrt(previous.scale / state.scale)
            try:
                for vector, subtract in modifications:
                    candidate = _cholesky_modify(candidate, vector, subtract=subtract)
            except np.linalg.LinAlgError:
                candidate = None
        return candidate

    def _store_factor(
        self,
        *,
        raw_moment: FloatArray,
        denominator: float,
        candidate: FloatArray | None = None,
    ) -> None:
        """Keep raw/output factors separate and rebuild after repair or instability."""
        self.cholesky_ = None
        self._raw_cholesky = None
        if not self.store_cholesky:
            return
        self._factor_covariance = self.covariance_.copy()
        if denominator <= 0 or not np.isfinite(self.covariance_).all():
            return
        # Also bound accumulation error for expanding streams with no window refresh.
        if self._factor_updates_since_rebuild >= 256:
            candidate = None
        if candidate is None:
            self._factor_updates_since_rebuild = 0
            self._factor_rebuilds += 1
            candidate = _try_cholesky(raw_moment)
        else:
            self._factor_updates += 1
            self._factor_updates_since_rebuild += self._candidate_rank_updates
        self._raw_cholesky = candidate
        if candidate is not None and np.array_equal(
            raw_moment / denominator, self.covariance_
        ):
            factor = candidate / np.sqrt(denominator)
        else:
            factor = _try_cholesky(self.covariance_)
        if factor is not None:
            factor.setflags(write=False)
        self.cholesky_ = factor

    def _update_masked(
        self,
        X: np.ndarray,
        *,
        weights: np.ndarray,
        mask: np.ndarray | None,
        first_call: bool,
    ) -> EmpiricalCovariance:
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
            covariance=True,
        )
        location, covariance = state.outputs(
            ddof=int(self.ddof), assume_centered=self.assume_centered
        )
        if covariance is None:
            raise RuntimeError("Missing covariance statistics")
        self._set_covariance(covariance)
        if first_call:
            self._factor_updates = self._factor_rebuilds = 0
            self._factor_updates_since_rebuild = 0
        self._store_factor(raw_moment=self.covariance_, denominator=1.0)
        # Pairwise moments no longer admit a single complete-data rank update.
        self._raw_cholesky = None
        self.location_ = location
        self._stream_parameters = (self.window_size, self.ddof, self.assume_centered)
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
