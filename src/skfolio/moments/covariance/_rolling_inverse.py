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


def _validate_rhs(rhs: ArrayLike, n_assets: int) -> FloatArray:
    """Validate each solve input, even when its covariance was checked earlier."""
    values = skv.check_array(rhs, ensure_2d=False, dtype=float)
    if values.ndim not in (1, 2) or values.shape[0] != n_assets:
        raise ValueError("rhs must have one row per fitted asset.")
    return values


_SOLVE_RTOL = 1e-9


def _factor_rcond(covariance: FloatArray, factor: FloatArray) -> float:
    """Estimate reciprocal conditioning from an existing factor in quadratic work."""
    if not np.isfinite(factor).all() or np.any(np.diag(factor) <= 0):
        raise ValueError("Invalid Cholesky factor.")
    rcond, info = sla.get_lapack_funcs("pocon", (factor,))(
        factor, np.linalg.norm(covariance, 1), uplo="L"
    )
    if info != 0 or not np.isfinite(rcond):
        raise np.linalg.LinAlgError("Could not estimate Cholesky conditioning.")
    return float(rcond)


def _require_condition(rcond: float, max_condition: float) -> None:
    """Reject unsafe inference explicitly; never insert an implicit ridge."""
    if rcond < 1 / max_condition:
        raise np.linalg.LinAlgError(
            "Covariance exceeds max_condition; explicitly regularize the "
            "covariance or wait for a better-conditioned observation window."
        )


def _check_solve(
    covariance: FloatArray, solution: FloatArray, rhs: FloatArray
) -> FloatArray:
    """Check every actual RHS using relative infinity residuals, including zero RHSs.

    This checks the requested solve, not the action on all possible directions.
    Finite results and residuals are required even when arithmetic overflows.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residual = covariance @ solution - rhs
        error = np.max(np.abs(residual), axis=0)
        scale = np.max(np.abs(rhs), axis=0)
        relative = np.divide(error, scale, out=np.zeros_like(error), where=scale != 0)
    if (
        not np.isfinite(solution).all()
        or not np.isfinite(residual).all()
        or not np.isfinite(relative).all()
        or np.any((scale == 0) & (error != 0))
        or np.any(relative > _SOLVE_RTOL)
    ):
        raise np.linalg.LinAlgError(
            "Solve residual exceeds 1e-9; rebuild or explicitly regularize "
            "the covariance before inference."
        )
    return solution


@dataclass(frozen=True, slots=True)
class _CovarianceSolveSnapshot:
    """Private fixed-covariance solver for repeated, possibly dependent queries.

    Construction owns a read-only copy of an already checked precision or lower
    Cholesky factor and the corresponding covariance. Each actual solve must
    satisfy the relative residual tolerance. Later estimator updates or mutations
    cannot change this solve problem. Take a new snapshot for a new covariance.
    This does not replace estimator covariance validation or periodic inverse audits.
    """

    _matrix: FloatArray
    _covariance: FloatArray
    _is_precision: bool
    _max_condition: float = 1e8

    def __post_init__(self) -> None:
        matrix = skv.check_array(self._matrix, dtype=float, order="F", copy=True)
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("A solve snapshot requires a square matrix.")
        covariance = skv.check_array(
            self._covariance, dtype=float, order="F", copy=True
        )
        if covariance.shape != matrix.shape:
            raise ValueError(
                "The snapshot covariance and solver must have matching shapes."
            )
        if not np.isfinite(self._max_condition) or self._max_condition <= 1:
            raise ValueError("max_condition must be finite and greater than one")
        if self._is_precision:
            with np.errstate(over="ignore", invalid="ignore"):
                condition = np.linalg.norm(covariance, 1) * np.linalg.norm(matrix, 1)
            if not np.isfinite(condition) or condition > self._max_condition:
                raise np.linalg.LinAlgError("Covariance exceeds max_condition.")
        else:
            _require_condition(_factor_rcond(covariance, matrix), self._max_condition)
        matrix.setflags(write=False)
        covariance.setflags(write=False)
        object.__setattr__(self, "_matrix", matrix)
        object.__setattr__(self, "_covariance", covariance)

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Solve against the fixed snapshot while validating every new RHS."""
        values = _validate_rhs(rhs, len(self._matrix))
        with np.errstate(over="ignore", invalid="ignore"):
            result = (
                self._matrix @ values
                if self._is_precision
                else sla.cho_solve((self._matrix, True), values, check_finite=False)
            )
        return _check_solve(self._covariance, result, values)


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
    Cholesky fallback is screened against the same condition limit; unsafe solves
    raise LinAlgError without changing moments or silently adding a ridge. Every
    returned solve is checked per RHS against a relative infinity residual of 1e-9.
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
        self.n_factor_condition_checks_ = 0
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
        self._conditioned_factor = None
        self.factor_rcond_ = 0.0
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
            if factor is not None:
                self.n_factor_condition_checks_ += 1
                self.factor_rcond_ = _factor_rcond(
                    self.covariance_ if repaired else raw_moment, factor
                )
                self._conditioned_factor = self.cholesky_
            if (
                factor is not None
                and not repaired
                and self.factor_rcond_ >= 1 / self.max_condition
            ):
                inverse = sla.cho_solve((factor, True), np.eye(len(factor)))
                logdet = float(2 * np.log(np.diag(factor)).sum())
                if not self._condition_ok(raw_moment, inverse) or not self._residual_ok(
                    raw_moment, inverse
                ):
                    inverse = None
            if inverse is None:
                # Keep the factor for diagnostics. Inference checks its condition
                # and raises when unsafe; covariance accumulation can still recover.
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

    def _get_cholesky(self, covariance: FloatArray) -> FloatArray:
        """Return a condition-screened factor, without implicit regularization."""
        if not np.isfinite(covariance).all():
            raise ValueError(
                "Covariance must be finite before solving a linear system."
            )
        factor = getattr(self, "cholesky_", None)
        current = np.array_equal(getattr(self, "_factor_covariance", None), covariance)
        if factor is not None and current:
            if factor is getattr(self, "_conditioned_factor", None):
                rcond = self.factor_rcond_
            else:
                rcond = _factor_rcond(covariance, factor)
        else:
            try:
                factor = sla.cholesky(covariance, lower=True, check_finite=False)
            except np.linalg.LinAlgError as error:
                raise np.linalg.LinAlgError(
                    "Covariance is singular or not positive definite; explicitly "
                    "regularize it before inference."
                ) from error
            rcond = _factor_rcond(covariance, factor)
        _require_condition(rcond, self.max_condition)
        return factor

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Return a checked solve or raise; unsafe queries never change learned state."""
        skv.check_is_fitted(self, "covariance_")
        values = _validate_rhs(rhs, len(self.covariance_))
        precision: FloatArray | None = getattr(self, "_precision", None)
        with np.errstate(over="ignore", invalid="ignore"):
            result = (
                precision @ values
                if precision is not None and self._has_current_precision()
                else sla.cho_solve(
                    (self._get_cholesky(self.covariance_), True),
                    values,
                    check_finite=False,
                )
            )
        return _check_solve(self.covariance_, result, values)

    def _solve_snapshot(self) -> _CovarianceSolveSnapshot:
        """Freeze this covariance's checked solver, retaining per-query safeguards.

        The snapshot deliberately solves the old system after estimator updates.
        Unsafe conditioning or query residuals raise, as they do in solve().
        """
        skv.check_is_fitted(self, "covariance_")
        precision: FloatArray | None = getattr(self, "_precision", None)
        if precision is not None and self._has_current_precision():
            return _CovarianceSolveSnapshot(
                precision,
                self.covariance_,
                _is_precision=True,
                _max_condition=self.max_condition,
            )
        return _CovarianceSolveSnapshot(
            self._get_cholesky(self.covariance_),
            self.covariance_,
            _is_precision=False,
            _max_condition=self.max_condition,
        )

    def score(self, X_test: ArrayLike, y: None = None) -> float:
        """Gaussian scoring with the checked precision and matching log determinant."""
        skv.check_is_fitted(self, "covariance_")
        data = skv.validate_data(
            self, X_test, reset=False, dtype=float, ensure_all_finite="allow-nan"
        )
        if not np.isfinite(data).all():
            return super().score(X_test, y)
        centered = data - self.location_
        solved = self.solve(centered.T).T
        distances = np.sum(solved * centered, axis=1)
        logdet = (
            self._logdet
            if self._has_current_precision()
            else float(2 * np.log(np.diag(self._get_cholesky(self.covariance_))).sum())
        )
        return float(
            -0.5 * (logdet + distances.mean() + data.shape[1] * np.log(2 * np.pi))
        )
