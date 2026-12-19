"""Update plus inference benchmarks, with an experimental inverse-update comparator.

Run with PYTHONPATH=src. Outputs CSV; no data or repository files are changed.
Sherman-Morrison is deliberately benchmark-only, not a supported estimator.
"""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import csv
import platform
import sys
import warnings
from statistics import median
from time import perf_counter

import numpy as np
import sklearn.utils.validation as skv
from threadpoolctl import threadpool_limits

from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.moments._empirical import _EmpiricalSummary
from skfolio.optimization import MeanRisk
from skfolio.prior import EmpiricalPrior
from skfolio.typing import ArrayLike, FloatArray


class _InverseCovariance(EmpiricalCovariance):
    """Finite-data Sherman-Morrison comparator sharing the same moment updates.

    Update the inverse of the *raw* centered moment matrix, then apply the
    covariance denominator. Rebuild on unstable downdates, repairs, and every
    256 calls. This comparator intentionally has no public API or support promise.
    """

    def _factor_candidate(
        self,
        *,
        previous: _EmpiricalSummary | None,
        state: _EmpiricalSummary,
        modifications: list[tuple[FloatArray, bool]],
        rebuilt: bool,
    ) -> None:
        inverse = getattr(self, "_raw_inverse", None)
        self._inverse_candidate = None
        if rebuilt or previous is None or inverse is None:
            return
        if getattr(self, "_inverse_age", 0) >= 256:
            return
        ratio = previous.scale / state.scale
        inverse = inverse / ratio
        logdet = self._raw_logdet + len(inverse) * np.log(ratio)
        for vector, subtract in modifications:
            product = inverse @ vector
            sign = -1 if subtract else 1
            correction = sign * float(vector @ product)
            denominator = 1 + correction
            if not np.isfinite(denominator) or denominator <= 1e-10:
                return
            inverse = inverse - (sign / denominator) * np.outer(product, product)
            logdet += np.log1p(correction)
        if np.isfinite(inverse).all():
            self._inverse_candidate = (inverse + inverse.T) * 0.5
            self._candidate_logdet = logdet

    def _store_factor(
        self,
        *,
        raw_moment: FloatArray,
        denominator: float,
        candidate: FloatArray | None = None,
    ) -> None:
        self.cholesky_ = self._raw_cholesky = None
        self._raw_inverse = self._precision = None
        if denominator <= 0 or not np.isfinite(self.covariance_).all():
            return
        inverse = getattr(self, "_inverse_candidate", None)
        if inverse is None:
            self._inverse_age = 0
            try:
                factor = np.linalg.cholesky(raw_moment)
                inverse = np.linalg.solve(raw_moment, np.eye(len(raw_moment)))
                logdet = 2 * np.log(np.diag(factor)).sum()
            except np.linalg.LinAlgError:
                inverse, logdet = None, np.nan
        else:
            self._inverse_age = getattr(self, "_inverse_age", 0) + 1
            logdet = self._candidate_logdet
        self._raw_inverse, self._raw_logdet = inverse, logdet
        if inverse is not None and np.array_equal(
            raw_moment / denominator, self.covariance_
        ):
            self._precision = inverse * denominator
            self._logdet = logdet - len(inverse) * np.log(denominator)
        else:
            # Repaired covariance may not admit subsequent raw inverse updates.
            factor = np.linalg.cholesky(self.covariance_)
            self._precision = np.linalg.solve(self.covariance_, np.eye(len(factor)))
            self._logdet = 2 * np.log(np.diag(factor)).sum()

    def score(self, X_test: ArrayLike, y: None = None) -> float:
        """Gaussian likelihood using the maintained precision and log determinant."""
        if self._precision is None:
            return super().score(X_test, y)
        data = skv.validate_data(self, X_test, reset=False, dtype=float)
        centered = data - self.location_
        distances = np.sum((centered @ self._precision) * centered, axis=1)
        return float(
            -0.5 * (self._logdet + distances.mean() + data.shape[1] * np.log(2 * np.pi))
        )

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Multiply by the maintained inverse for the finite benchmark problem."""
        if self._precision is None:
            return super().solve(rhs)
        values = np.asarray(rhs, dtype=float)
        if (
            values.ndim not in (1, 2)
            or values.shape[0] != self.n_features_in_
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid right-hand side")
        return self._precision @ values


def _estimator(method: str, window: int | None, nearest: bool) -> EmpiricalCovariance:
    cls = _InverseCovariance if method == "inverse" else EmpiricalCovariance
    return cls(
        window_size=window,
        nearest=nearest,
        store_cholesky=method in ("cholesky", "inverse"),
    )


def _run(
    X: FloatArray,
    heldout: FloatArray,
    *,
    method: str,
    workflow: str,
    window: int | None,
    warmup: int,
    block: int,
    nearest: bool,
) -> tuple[float, FloatArray]:
    """Time updates and inference, retaining every output for untimed validation."""
    covariance = _estimator(method, window, nearest)
    if workflow == "mean_risk":
        model = MeanRisk(
            prior_estimator=EmpiricalPrior(
                mu_estimator=EmpiricalMu(window_size=window),
                covariance_estimator=covariance,
                max_history=window or warmup,
            )
        )
    else:
        model = covariance
    model.fit(X[:warmup])
    results = []
    start_time = perf_counter()
    for start in range(warmup, len(X), block):
        stop = min(start + block, len(X))
        if method == "batch":
            first = max(0, stop - window) if window else 0
            model.fit(X[first:stop])
        else:
            model.partial_fit(X[start:stop])
        if workflow == "score":
            result = np.array([model.score(heldout)])
        elif workflow == "solve":
            result = model.solve(np.ones(X.shape[1]))
            result = result / result.sum()  # Unconstrained fully invested GMV.
        else:
            result = model.weights_
        results.append(result)
    return perf_counter() - start_time, np.asarray(results)


def stress_check() -> None:
    """Validate rolling inverse updates and recovery before timing anything."""
    rng = np.random.default_rng(105)
    for correlated in (False, True):
        X = rng.normal(size=(350, 4))
        if correlated:
            X[:, -1] = X[:, 0] + 1e-3 * X[:, -1]
        model = _InverseCovariance(window_size=31, store_cholesky=True).fit(X[:31])
        for stop in range(32, len(X) + 1):
            model.partial_fit(X[stop - 1 : stop])
            direct = EmpiricalCovariance().fit(X[stop - 31 : stop])
            solution = model.solve(np.ones(4))
            exact = direct.solve(np.ones(4))
            # Forward error grows with conditioning; also check scaled residuals.
            tolerance = 512 * np.finfo(float).eps * np.linalg.cond(direct.covariance_)
            error = np.linalg.norm(solution - exact) / max(1.0, np.linalg.norm(exact))
            assert error < max(1e-10, tolerance), (error, tolerance)
            residual = np.linalg.norm(model.covariance_ @ solution - np.ones(4))
            scale = np.linalg.norm(model.covariance_) * np.linalg.norm(solution) + 2
            assert residual / scale < 1e-9
    # Singular warmup and a downdate into a rank-deficient rolling window.
    X = rng.normal(size=(12, 4))
    X[6:, -1] = X[6:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = _InverseCovariance(window_size=6, store_cholesky=True).partial_fit(
            X[:1]
        )
        assert model._precision is None
        for row in X[1:]:
            model.partial_fit(row[None, :])
        assert np.isfinite(model.solve(np.ones(4))).all()
        assert model._inverse_age == 0


def main() -> None:
    """Measure paired workflows with numerical checks and single-thread BLAS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=int, nargs="+", default=[20, 100])
    parser.add_argument("--windows", type=int, nargs="+", default=[0, 252])
    parser.add_argument("--warmup", type=int, default=1260)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--workflows",
        nargs="+",
        choices=["score", "solve", "mean_risk"],
        default=["score", "solve"],
    )
    parser.add_argument("--no-nearest", action="store_true")
    args = parser.parse_args()
    if (
        min([*args.assets, args.updates, args.warmup, args.block_size, args.repeats])
        < 1
        or min(args.windows) < 0
    ):
        parser.error("Sizes must be positive; windows may be zero.")
    if min([w for w in args.windows if w] + [args.warmup]) <= max(args.assets):
        parser.error("Use more warmup/window observations than assets.")
    print(
        f"# Python {platform.python_version()}, NumPy {np.__version__}, platform {platform.platform()}"
    )
    print(f"# {vars(args)}, BLAS threads=1; timings exclude initial fit")
    fields = [
        "assets",
        "window",
        "workflow",
        "method",
        "updates",
        "block_size",
        "milliseconds",
        "speedup",
        "max_absolute_error",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    with threadpool_limits(limits=1, user_api="blas"):
        stress_check()
        for p in args.assets:
            for size in args.windows:
                window = size or None
                warmup = window or args.warmup
                rng = np.random.default_rng(105)
                X = rng.normal(
                    scale=0.01, size=(warmup + args.updates * args.block_size, p)
                )
                heldout = rng.normal(scale=0.01, size=(16, p))
                for workflow in args.workflows:
                    methods = ["batch", "moments", "cholesky"]
                    if workflow != "mean_risk":
                        methods.append("inverse")
                    kwargs = dict(
                        workflow=workflow,
                        window=window,
                        warmup=warmup,
                        block=args.block_size,
                        nearest=not args.no_nearest,
                    )
                    outputs = {
                        method: _run(X, heldout, method=method, **kwargs)[1]
                        for method in methods
                    }
                    expected = outputs["batch"]
                    atol = 2e-5 if workflow == "mean_risk" else 1e-9
                    for values in outputs.values():
                        np.testing.assert_allclose(
                            values, expected, rtol=1e-7, atol=atol
                        )
                    times = {method: [] for method in methods}
                    errors = {method: 0.0 for method in methods}
                    for repeat in range(args.repeats):
                        for method in methods if repeat % 2 == 0 else methods[::-1]:
                            elapsed, values = _run(X, heldout, method=method, **kwargs)
                            np.testing.assert_allclose(
                                values, expected, rtol=1e-7, atol=atol
                            )
                            errors[method] = max(
                                errors[method], float(np.max(np.abs(values - expected)))
                            )
                            times[method].append(elapsed)
                    baseline = median(times["batch"])
                    for method in methods:
                        elapsed = median(times[method])
                        writer.writerow(
                            dict(
                                assets=p,
                                window=window or "expanding",
                                workflow=workflow,
                                method=method,
                                updates=args.updates,
                                block_size=args.block_size,
                                milliseconds=f"{1000 * elapsed:.3f}",
                                speedup=f"{baseline / elapsed:.3f}",
                                max_absolute_error=f"{errors[method]:.3e}",
                            )
                        )
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
