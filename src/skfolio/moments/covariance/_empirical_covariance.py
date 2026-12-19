"""Empirical Covariance Estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

import numbers
from typing import ClassVar

import numpy as np
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv

from skfolio.moments._cholesky import _cholesky_modify, _try_cholesky
from skfolio.moments._empirical import _RollingWindow
from skfolio.moments.covariance._base import BaseCovariance
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.tools import (
    _normalize_sample_weight,
    _validate_positive_integer,
    _validate_sample_weight,
    apply_window_size,
)


class EmpiricalCovariance(BaseCovariance):
    r"""Empirical Covariance estimator.

    ``fit`` resets the estimate; ``partial_fit`` updates it with unweighted,
    finite observations in a fixed asset order. Incremental updates maintain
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

    Attributes
    ----------
    covariance_ : ndarray of shape (n_assets, n_assets)
        Estimated covariance matrix. During incremental warmup it contains NaN:
        at least ``ddof + 1`` observations are needed, and at least two when
        centering. Batch ``fit`` still requires an estimable covariance.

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
        Number of observations currently contributing to the estimate.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of assets seen during `fit`. Defined only when `X`
        has assets names that are all strings.
    """

    # Preserve unweighted results in existing metadata-routing pipelines.
    # TODO: Remove WARN after an announced transition to explicit weight requests.
    __metadata_request__fit: ClassVar[dict[str, str]] = {"sample_weight": skm.WARN}

    n_samples_seen_: int
    n_observations_: int
    _stream_parameters: tuple[int | None, int, bool]
    _weighted_fit: bool
    _origin: FloatArray
    _mean: FloatArray
    _scatter: FloatArray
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

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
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

        Returns
        -------
        self : EmpiricalCovariance
            Fitted estimator.
        """
        X = skv.validate_data(self, X, dtype=float)
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
        n_observations_full = X.shape[0]
        X = apply_window_size(X, window_size=self.window_size)

        n_observations, _ = X.shape

        if not isinstance(self.ddof, numbers.Integral) or self.ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {self.ddof}")
        if self.ddof >= n_observations:
            raise ValueError(
                "ddof must be strictly less than the number of observations, "
                f"got ddof={self.ddof} and n_observations={n_observations}"
            )

        if sample_weight is not None:
            sample_weight = _validate_sample_weight(
                sample_weight, n_observations=n_observations_full
            )
            sample_weight = apply_window_size(
                sample_weight, window_size=self.window_size
            )
            if not sample_weight.any():
                raise ValueError(
                    "sample_weight must contain at least one positive weight."
                )
            weights = _normalize_sample_weight(sample_weight)
            sum_squared_weights = float(weights @ weights)
            correction = 1.0 - int(self.ddof) * sum_squared_weights
            # Rounding can leave a correction of a few eps where it is exactly zero.
            if correction <= n_observations * np.finfo(float).eps:
                raise ValueError(
                    "sample_weight gives too few effective observations for "
                    f"ddof={self.ddof}: the effective number of observations "
                    f"1 / sum(w**2) = {1.0 / sum_squared_weights:.6g} must be "
                    "strictly greater than ddof."
                )
            if self.assume_centered:
                self.location_ = np.zeros(X.shape[1])
                deviations = X
            else:
                self.location_ = weights @ X
                deviations = X - self.location_
            # Square-root weighting lets NumPy use a symmetric matrix product.
            scaled = deviations * np.sqrt(weights)[:, np.newaxis]
            covariance = scaled.T @ scaled / correction
        else:
            origin = X[0].copy()
            mean, scatter = _centered_moments(X - origin)
            self.location_ = (
                np.zeros(X.shape[1]) if self.assume_centered else origin + mean
            )
            covariance = (X.T @ X if self.assume_centered else scatter.copy()) / (
                n_observations - self.ddof
            )

        self._set_covariance(covariance)
        self._weighted_fit = sample_weight is not None
        self._stream_parameters = (self.window_size, self.ddof, self.assume_centered)
        self.n_samples_seen_ = n_observations_full
        self.n_observations_ = n_observations
        self._since_refresh = 0
        self._window = None
        if sample_weight is None:
            self._origin, self._mean, self._scatter = origin, mean, scatter
            if self.window_size is not None:
                self._window = _RollingWindow(self.window_size, X.shape[1])
                self._window.append(X)
        raw_moment = covariance * (n_observations - self.ddof)
        self._factor_updates = self._factor_rebuilds = 0
        self._factor_updates_since_rebuild = 0
        self._store_factor(
            raw_moment=raw_moment, denominator=n_observations - self.ddof
        )
        return self

    def partial_fit(self, X: ArrayLike, y: None = None) -> EmpiricalCovariance:
        """Update covariance with one row or a block of new, unweighted returns.

        Rows must arrive in chronological order. A fixed window retains the most
        recent observations across calls. Expanding updates store only moments;
        rolling updates also store a bounded observation buffer. The covariance
        is NaN during startup until enough observations are available. A window
        too short to ever leave warmup is rejected.

        Weighted batch fits cannot be continued with this unweighted method;
        call ``fit`` without weights to reset first. An update that fails input
        validation or covariance validation does not consume any observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Finite returns. Pass a single observation as a two-dimensional array.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : EmpiricalCovariance
            Updated estimator.
        """
        first_call = not hasattr(self, "n_samples_seen_")
        parameters = (self.window_size, self.ddof, self.assume_centered)
        if not first_call:
            if self._weighted_fit:
                raise ValueError("Call fit without sample_weight before partial_fit.")
            if parameters != self._stream_parameters:
                raise ValueError(
                    "Changing moment parameters requires fit to reset state."
                )
        if not isinstance(self.ddof, numbers.Integral) or self.ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {self.ddof}")
        minimum = max(self.ddof + 1, 1 if self.assume_centered else 2)
        if self.window_size is not None:
            _validate_positive_integer(self.window_size, "window_size")
            if self.window_size < minimum:
                raise ValueError(
                    "window_size is too small to estimate this covariance."
                )
        X = skv.validate_data(self, X, reset=first_call, dtype=float)
        n_new, n_assets = X.shape
        window = None if first_call else self._window
        since_refresh = 0 if first_call else self._since_refresh
        modifications = []
        candidate_factor = None if first_call else self._raw_cholesky
        rebuild = first_call or (
            self.window_size is not None and n_new >= self.window_size
        )
        # Periodically recompute from retained rows to bound downdate roundoff.
        # This costs one batch calculation per window, rather than per update.
        refresh = window is not None and since_refresh + n_new >= len(window.values)
        if rebuild or refresh:
            retained = X
            if not rebuild and window is not None:
                retained = np.concatenate((window.array(), X))
            retained = apply_window_size(retained, window_size=self.window_size)
            origin = retained[0].copy()
            mean, scatter = _centered_moments(retained - origin)
            count = len(retained)
            since_refresh = 0
        else:
            origin = self._origin
            mean, scatter = self._mean, self._scatter
            count = self.n_observations_
            if window is not None:
                expired = window.expired(n_new)
                if len(expired):
                    removed_mean, removed_scatter = _centered_moments(expired - origin)
                    remaining = count - len(expired)
                    if self.store_cholesky:
                        if self.assume_centered:
                            modifications.extend((row, True) for row in expired)
                        else:
                            deviations = expired - origin - removed_mean
                            modifications.extend((row, True) for row in deviations)
                            modifications.append(
                                (
                                    (removed_mean - mean)
                                    * np.sqrt(count * len(expired) / remaining),
                                    True,
                                )
                            )
                    delta = removed_mean - mean
                    scatter = (
                        scatter
                        - removed_scatter
                        - np.outer(delta, delta) * (count * len(expired) / remaining)
                    )
                    mean = mean - delta * (len(expired) / remaining)
                    count = remaining
            incoming_mean, incoming_scatter = _centered_moments(X - origin)
            delta = incoming_mean - mean
            if self.store_cholesky:
                if self.assume_centered:
                    modifications.extend((row, False) for row in X)
                else:
                    modifications.extend(
                        (row, False) for row in X - origin - incoming_mean
                    )
                    modifications.append(
                        (delta * np.sqrt(count * n_new / (count + n_new)), False)
                    )
            scatter = (
                scatter
                + incoming_scatter
                + np.outer(delta, delta) * (count * n_new / (count + n_new))
            )
            mean = mean + delta * (n_new / (count + n_new))
            count += n_new
            since_refresh += n_new

        location = origin + mean
        if count < minimum:
            covariance = np.full((n_assets, n_assets), np.nan)
        else:
            covariance = scatter.copy()
            if self.assume_centered:
                covariance += count * np.outer(location, location)
            covariance /= count - self.ddof
        # The raw factor is independent of positive-definite output repair.
        raw_moment = scatter.copy()
        if self.assume_centered:
            raw_moment += count * np.outer(location, location)
        if (
            self.store_cholesky
            and candidate_factor is not None
            and not (rebuild or refresh)
        ):
            try:
                for vector, subtract in modifications:
                    candidate_factor = _cholesky_modify(
                        candidate_factor, vector, subtract=subtract
                    )
            except np.linalg.LinAlgError:
                candidate_factor = None
        else:
            candidate_factor = None
        # Validate/repair a copy; repairs must never become the next raw moment.
        self._set_covariance(covariance)
        if first_call:
            window = (
                None
                if self.window_size is None
                else _RollingWindow(self.window_size, n_assets)
            )
            self.n_samples_seen_ = 0
            self._factor_updates = self._factor_rebuilds = 0
            self._factor_updates_since_rebuild = 0
        if window is not None:
            window.append(X)
        self._origin, self._mean, self._scatter = origin, mean, scatter
        self._window = window
        self._since_refresh = since_refresh
        self._stream_parameters = parameters
        self._weighted_fit = False
        self.n_samples_seen_ += n_new
        self.n_observations_ = count
        self.location_ = np.zeros(n_assets) if self.assume_centered else location
        self._store_factor(
            raw_moment=raw_moment,
            denominator=count - self.ddof,
            candidate=candidate_factor,
        )
        return self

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
            self._factor_updates_since_rebuild += 1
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


def _centered_moments(X: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a block's mean and unnormalized centered second moment."""
    mean = X.mean(axis=0)
    deviations = X - mean
    return mean, deviations.T @ deviations
