"""Private rolling-inverse experiment; deliberately absent from public exports."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numbers
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import sklearn.utils.validation as skv

from skfolio.moments._cholesky import _try_cholesky
from skfolio.moments._empirical import _EmpiricalSummary
from skfolio.moments.covariance._empirical_covariance import EmpiricalCovariance
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.stats import safe_cholesky


def _validate_rhs(rhs: ArrayLike, n_assets: int) -> FloatArray:
    """Validate each solve input, even when its covariance was checked earlier."""
    values = skv.check_array(rhs, ensure_2d=False, dtype=float)
    if values.ndim not in (1, 2) or values.shape[0] != n_assets:
        raise ValueError("rhs must have one row per fitted asset.")
    return values


@dataclass(frozen=True, slots=True)
class _CovarianceSolveSnapshot:
    """Private fixed-covariance solver for repeated, possibly dependent queries.

    Construction owns a read-only copy of an already checked precision or lower
    Cholesky factor. Later estimator updates or mutations cannot change this solve
    problem. The caller must take a new snapshot to use an updated covariance.
    This does not bypass estimator covariance validation or inverse audits.
    """

    _matrix: FloatArray
    _is_precision: bool

    def __post_init__(self) -> None:
        matrix = skv.check_array(self._matrix, dtype=float, order="F", copy=True)
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("A solve snapshot requires a square matrix.")
        matrix.setflags(write=False)
        object.__setattr__(self, "_matrix", matrix)

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Solve against the fixed snapshot while validating every new RHS."""
        values = _validate_rhs(rhs, len(self._matrix))
        if self._is_precision:
            return self._matrix @ values
        return sla.cho_solve((self._matrix, True), values, check_finite=False)


def _precision_modify(
    precision: FloatArray,
    logdet: float,
    vector: FloatArray,
    *,
    subtract: bool,
) -> tuple[FloatArray, float]:
    """Apply Sherman-Morrison and the determinant lemma without mutating inputs."""
    product = precision @ vector
    quadratic = float(vector @ product)
    sign = -1 if subtract else 1
    denominator = 1.0 + sign * quadratic
    if not np.isfinite(quadratic) or quadratic < 0 or denominator <= 1e-8:
        raise np.linalg.LinAlgError("Unsafe inverse update or downdate")
    with np.errstate(over="ignore", invalid="ignore"):
        result = precision - (sign / denominator) * np.outer(product, product)
    updated_logdet = logdet + float(np.log1p(sign * quadratic))
    if not np.isfinite(result).all() or not np.isfinite(updated_logdet):
        raise np.linalg.LinAlgError("Nonfinite inverse update")
    return result, updated_logdet


class _RollingInverseCovariance(EmpiricalCovariance):
    """Experimental precision cache for complete-data weighted rolling moments.

    This is not a public estimator. It reuses the empirical moment update vectors,
    including mean shifts. Count rank modifications, not calls, toward rebuilding.
    Check the full inverse residual periodically and a condition bound each time.
    Ill-conditioned, repaired or nonfinite states fall back to Cholesky inference.
    Missing data and schema changes never reuse complete-data rank updates.
    """

    def __init__(
        self,
        window_size: int | None = None,
        ddof: int = 1,
        assume_centered: bool = False,
        nearest: bool = True,
        higham: bool = False,
        higham_max_iteration: int = 100,
        allow_new_assets: bool = False,
        refresh_interval: int = 128,
        check_interval: int = 16,
        max_condition: float = 1e8,
    ) -> None:
        super().__init__(
            window_size=window_size,
            ddof=ddof,
            assume_centered=assume_centered,
            nearest=nearest,
            higham=higham,
            higham_max_iteration=higham_max_iteration,
            store_cholesky=True,  # Ask the shared engine for exact rank modifications.
            allow_new_assets=allow_new_assets,
        )
        self.refresh_interval = refresh_interval
        self.check_interval = check_interval
        self.max_condition = max_condition

    def _reset_inverse(self) -> None:
        """Validate experimental controls and reset diagnostics on fit."""
        for name in ("refresh_interval", "check_interval"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.max_condition) or self.max_condition <= 1:
            raise ValueError("max_condition must be finite and greater than one")
        self.n_precision_updates_ = 0
        self.n_precision_rebuilds_ = 0
        self.n_precision_fallbacks_ = 0
        self.n_residual_checks_ = 0
        self._inverse_age = 0
        self._checked_age = 0
        self._raw_inverse = None

    def _factor_candidate(
        self,
        *,
        previous: _EmpiricalSummary | None,
        state: _EmpiricalSummary,
        modifications: list[tuple[FloatArray, bool]],
        rebuilt: bool,
    ) -> None:
        """Stage a raw-moment inverse using the shared weighted update vectors."""
        if previous is None:
            self._reset_inverse()
        self._inverse_candidate = None
        self._candidate_age = self._inverse_age + len(modifications)
        if rebuilt or previous is None or self._raw_inverse is None:
            return
        if self._candidate_age >= self.refresh_interval:
            return
        ratio = previous.scale / state.scale
        if ratio <= 0:
            return
        with np.errstate(over="ignore", invalid="ignore"):
            inverse = self._raw_inverse / ratio
        logdet = self._raw_logdet + len(inverse) * np.log(ratio)
        if not np.isfinite(inverse).all() or not np.isfinite(logdet):
            return
        try:
            for vector, subtract in modifications:
                inverse, logdet = _precision_modify(
                    inverse, logdet, vector, subtract=subtract
                )
        except np.linalg.LinAlgError:
            return
        self._inverse_candidate = (inverse + inverse.T) * 0.5
        self._candidate_logdet = logdet

    def _condition_ok(self, matrix: FloatArray, inverse: FloatArray) -> bool:
        """Bound the one-norm condition number without another factorization."""
        with np.errstate(over="ignore", invalid="ignore"):
            condition = float(np.linalg.norm(matrix, 1) * np.linalg.norm(inverse, 1))
        return np.isfinite(condition) and condition <= self.max_condition

    def _residual_ok(self, matrix: FloatArray, inverse: FloatArray) -> bool:
        """Audit all directions, rather than relying on a few residual probes."""
        self.n_residual_checks_ += 1
        residual = matrix @ inverse
        residual.flat[:: len(matrix) + 1] -= 1.0
        return bool(np.linalg.norm(residual, np.inf) <= 1e-9)

    def _store_factor(
        self,
        *,
        raw_moment: FloatArray,
        denominator: float,
        candidate: FloatArray | None = None,
    ) -> None:
        """Commit a checked precision or rebuild/fall back using the actual covariance."""
        self.cholesky_ = self._raw_cholesky = None
        self._raw_inverse = self._precision = None
        snapshot = self.covariance_.copy()
        snapshot.setflags(write=False)
        self._factor_covariance = self._inverse_snapshot = snapshot
        self._last_inverse_action = "warmup"
        if denominator <= 0 or not np.isfinite(self.covariance_).all():
            return
        repaired = not np.array_equal(raw_moment / denominator, self.covariance_)
        inverse = None if repaired else self._inverse_candidate
        if inverse is not None:
            audit_due = self._candidate_age - self._checked_age >= self.check_interval
            if not self._condition_ok(raw_moment, inverse) or (
                audit_due and not self._residual_ok(raw_moment, inverse)
            ):
                inverse = None
            elif audit_due:
                self._checked_age = self._candidate_age
        if inverse is None:
            self.n_precision_rebuilds_ += 1
            self._inverse_age = self._checked_age = 0
            factor = _try_cholesky(self.covariance_ if repaired else raw_moment)
            self.cholesky_ = (
                factor if repaired or factor is None else factor / np.sqrt(denominator)
            )
            self._last_inverse_action = "rebuild"
            if factor is not None and not repaired:
                inverse = sla.cho_solve((factor, True), np.eye(len(factor)))
                logdet = float(2 * np.log(np.diag(factor)).sum())
                if not self._condition_ok(raw_moment, inverse) or not self._residual_ok(
                    raw_moment, inverse
                ):
                    inverse = None
            if inverse is None:
                # Preserve the base solver's factorization/regularization contract,
                # including rounding-sensitive singular covariance matrices.
                try:
                    self.cholesky_ = safe_cholesky(self.covariance_)
                except ValueError:
                    self.cholesky_ = None
                self.n_precision_fallbacks_ += 1
                self._last_inverse_action = "cholesky_fallback"
        else:
            self.n_precision_updates_ += 1
            self._inverse_age = self._candidate_age
            self._last_inverse_action = "rank_update"
            logdet = self._candidate_logdet
        if inverse is not None:
            self._raw_inverse = inverse
            self._raw_logdet = logdet
            self._precision = inverse * denominator
            self._precision.setflags(write=False)
            self._logdet = logdet - len(inverse) * np.log(denominator)
        if self.cholesky_ is not None:
            self.cholesky_.setflags(write=False)

    def _update_masked(
        self,
        X: np.ndarray,
        *,
        weights: np.ndarray,
        mask: np.ndarray | None,
        first_call: bool,
    ) -> _RollingInverseCovariance:
        """Rebuild for pairwise/membership updates; never reuse an old candidate."""
        if first_call:
            self._reset_inverse()
        self._inverse_candidate = None
        super()._update_masked(X, weights=weights, mask=mask, first_call=first_call)
        self._raw_inverse = None
        return self

    def _has_current_precision(self) -> bool:
        """Reject a stale cache if a caller has changed covariance_ directly."""
        return getattr(self, "_precision", None) is not None and np.array_equal(
            self._inverse_snapshot, self.covariance_
        )

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Reuse a checked precision for finite systems; otherwise use the base solver."""
        skv.check_is_fitted(self, "covariance_")
        precision: FloatArray | None = getattr(self, "_precision", None)
        if precision is None or not self._has_current_precision():
            return super().solve(rhs)
        values = _validate_rhs(rhs, self.n_features_in_)
        return precision @ values

    def _solve_snapshot(self) -> _CovarianceSolveSnapshot:
        """Freeze this covariance's solver; subsequent updates need a new snapshot.

        Unlike solve(), the returned object deliberately solves the old system
        after the estimator changes. Singular/repaired states use the same safe
        Cholesky fallback as solve(). This is a private experimental interface.
        """
        skv.check_is_fitted(self, "covariance_")
        precision: FloatArray | None = getattr(self, "_precision", None)
        if precision is not None and self._has_current_precision():
            return _CovarianceSolveSnapshot(precision, _is_precision=True)
        if not np.isfinite(self.covariance_).all():
            raise ValueError(
                "Covariance must be finite before solving a linear system."
            )
        return _CovarianceSolveSnapshot(
            self._get_cholesky(self.covariance_), _is_precision=False
        )

    def score(self, X_test: ArrayLike, y: None = None) -> float:
        """Gaussian scoring with the checked precision and matching log determinant."""
        skv.check_is_fitted(self, "covariance_")
        if not self._has_current_precision():
            return super().score(X_test, y)
        data = skv.validate_data(
            self, X_test, reset=False, dtype=float, ensure_all_finite="allow-nan"
        )
        if not np.isfinite(data).all():
            return super().score(X_test, y)
        centered = data - self.location_
        distances = np.sum((centered @ self._precision) * centered, axis=1)
        return float(
            -0.5 * (self._logdet + distances.mean() + data.shape[1] * np.log(2 * np.pi))
        )
