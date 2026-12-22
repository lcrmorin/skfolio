"""Compare repeated rolling solves with fresh factors, cached factors and inverses.

Run with PYTHONPATH=src. The nearest option controls covariance validation/repair;
input checks and inverse safeguards remain. Validation and diagnostics are outside
timing; no benchmark writes package state.
"""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import csv
import platform
import sys
from collections.abc import Sequence
from statistics import median
from time import perf_counter, process_time

import numpy as np
import scipy.linalg as sla
from threadpoolctl import threadpool_limits

from skfolio.moments import EmpiricalCovariance
from skfolio.moments.covariance._rolling_inverse import (
    _CovarianceSolveSnapshot,
    _RollingInverseCovariance,
)
from skfolio.typing import FloatArray
from skfolio.utils.stats import safe_cholesky


class _RefactorCovariance(EmpiricalCovariance):
    """Fair baseline: factor once per update and reuse it across all solves."""

    def _store_factor(
        self,
        *,
        raw_moment: FloatArray,
        denominator: float,
        candidate: FloatArray | None = None,
    ) -> None:
        self._raw_cholesky = None
        self._factor_covariance = self.covariance_.copy()
        self.cholesky_ = safe_cholesky(self.covariance_)
        self._factor_rebuilds += 1


def _model(method: str, window: int, *, nearest: bool = True) -> EmpiricalCovariance:
    """Construct comparable estimators with an explicit covariance-repair policy."""
    if method == "inverse":
        return _RollingInverseCovariance(window_size=window, nearest=nearest)
    if method == "cached_factor":
        return _RefactorCovariance(window_size=window, nearest=nearest)
    return EmpiricalCovariance(
        window_size=window, store_cholesky=method == "rank_cholesky", nearest=nearest
    )


def _run(
    X: FloatArray,
    queries: Sequence[FloatArray],
    *,
    window: int,
    method: str,
    validate: bool,
    query_mode: str,
    solver_access: str = "estimator",
    nearest: bool = True,
) -> dict:
    """Measure updates and repeated solves separately and verify independent references."""
    model = _model(method, window, nearest=nearest).fit(X[:window])
    updates = solves = cpu = 0.0
    packed = np.concatenate(queries, axis=1) if query_mode == "batched" else None
    fingerprints = []
    max_residual = max_forward = max_covariance_error = 0.0
    counters = (
        "n_precision_updates_",
        "n_precision_rebuilds_",
        "n_precision_fallbacks_",
        "n_residual_checks_",
    )
    initial = {name: getattr(model, name, 0) for name in counters}
    for i in range(window, len(X)):
        cpu_start = process_time()
        start = perf_counter()
        model.partial_fit(X[i : i + 1])
        updated = perf_counter()
        solve = model.solve
        if solver_access == "snapshot":
            snapshot = (
                model._solve_snapshot()
                if isinstance(model, _RollingInverseCovariance)
                else _CovarianceSolveSnapshot(
                    model._get_cholesky(model.covariance_),
                    model.covariance_,
                    _is_precision=False,
                )
            )
            solve = snapshot.solve
        used_queries = queries
        if query_mode == "dependent":
            results, used_queries = [], []
            for query in queries:
                rhs = query
                if results:
                    previous = results[-1]
                    rhs = query + 0.1 * previous / max(np.linalg.norm(previous), 1.0)
                used_queries.append(rhs)
                results.append(solve(rhs))
            finished = perf_counter()
        elif packed is None:
            results = [solve(rhs) for rhs in queries]
            finished = perf_counter()
        else:
            combined = solve(packed)
            finished = perf_counter()
            results = np.split(combined, len(queries), axis=1)
        cpu += process_time() - cpu_start
        updates += updated - start
        solves += finished - updated
        fingerprints.append(
            [
                float(np.sum(result * rhs))
                for result, rhs in zip(results, used_queries, strict=True)
            ]
        )
        if validate:
            covariance = np.cov(X[i - window + 1 : i + 1], rowvar=False)
            np.testing.assert_allclose(
                model.covariance_, covariance, rtol=1e-10, atol=1e-13
            )
            max_covariance_error = max(
                max_covariance_error,
                float(np.max(np.abs(model.covariance_ - covariance))),
            )
            rhs = np.concatenate(used_queries, axis=1)
            actual = np.concatenate(results, axis=1)
            factor = sla.cholesky(covariance, lower=True)
            expected = sla.cho_solve((factor, True), rhs)
            np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-9)
            forward = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            residual = np.linalg.norm(covariance @ actual - rhs) / (
                np.linalg.norm(covariance) * np.linalg.norm(actual)
                + np.linalg.norm(rhs)
            )
            if residual > 1e-11:
                raise AssertionError(f"Large scaled solve residual: {residual}")
            max_residual, max_forward = (
                max(max_residual, residual),
                max(max_forward, forward),
            )
    return dict(
        update_ms=updates * 1000,
        solve_ms=solves * 1000,
        total_ms=(updates + solves) * 1000,
        cpu_ms=cpu * 1000,
        fingerprints=np.asarray(fingerprints),
        max_residual=max_residual,
        max_forward_error=max_forward,
        max_covariance_error=max_covariance_error,
        **{
            name.removesuffix("_"): getattr(model, name, 0) - initial[name]
            for name in counters
        },
    )


def main() -> None:
    """Run single-thread BLAS measurements with rotating estimator order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--queries", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--rhs-columns", type=int, default=4)
    parser.add_argument(
        "--query-mode",
        choices=["repeated", "batched", "dependent"],
        default="repeated",
        help="Batch independent queries into one multi-RHS solve as an additional control.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--nearest",
        nargs="+",
        choices=["true", "false"],
        default=["true"],
        help="Compare the covariance validation/repair path on and off in one run.",
    )
    parser.add_argument(
        "--solver-access",
        nargs="+",
        choices=["estimator", "snapshot"],
        default=["estimator"],
        help="Include both to rotate regular calls and frozen solver access fairly.",
    )
    parser.add_argument("--seed", type=int, default=105)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["fresh_factor", "cached_factor", "rank_cholesky", "inverse"],
        choices=["fresh_factor", "cached_factor", "rank_cholesky", "inverse"],
    )
    parser.add_argument("--window", type=int, help="Default: max(252, 2 * assets)")
    args = parser.parse_args()
    if (
        min([*args.assets, args.updates, *args.queries, args.rhs_columns, args.repeats])
        < 1
    ):
        parser.error("Sizes must be positive")
    if args.window is not None and args.window <= max(args.assets):
        parser.error(
            "Use more rolling observations than assets in this timing benchmark"
        )
    methods = args.methods
    if "snapshot" in args.solver_access and any(
        method not in ("cached_factor", "rank_cholesky", "inverse")
        for method in methods
    ):
        parser.error("Snapshot comparisons exclude fresh_factor; use cached_factor")
    cases = [
        (method, access, nearest == "true")
        for access in args.solver_access
        for method in methods
        for nearest in args.nearest
    ]
    print(
        f"# Python={platform.python_version()}, NumPy={np.__version__}, platform={platform.platform()}"
    )
    print(
        f"# {vars(args)}; BLAS threads=1; timings exclude fit, validation and diagnostics",
        flush=True,
    )
    fields = [
        "assets",
        "window",
        "updates",
        "queries",
        "rhs_columns",
        "query_mode",
        "solver_access",
        "method",
        "nearest",
        "checked_queries",
        "update_ms",
        "solve_ms",
        "total_ms",
        "cpu_ms",
        "min_total_ms",
        "max_total_ms",
        "speedup_vs_fresh",
        "speedup_vs_cached",
        "speedup_vs_estimator",
        "speedup_vs_nearest",
        "max_residual",
        "max_forward_error",
        "max_covariance_error",
        "n_precision_updates",
        "n_precision_rebuilds",
        "n_precision_fallbacks",
        "n_residual_checks",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    with threadpool_limits(limits=1, user_api="blas"):
        for p in args.assets:
            window = args.window or max(252, 2 * p)
            rng = np.random.default_rng(args.seed)
            X = rng.normal(scale=0.01, size=(window + args.updates, p))
            all_queries = [
                rng.normal(size=(p, args.rhs_columns)) for _ in range(max(args.queries))
            ]
            for count in args.queries:
                queries = all_queries[:count]
                checked = {
                    (method, access, nearest): _run(
                        X,
                        queries,
                        window=window,
                        method=method,
                        validate=True,
                        query_mode=args.query_mode,
                        solver_access=access,
                        nearest=nearest,
                    )
                    for method, access, nearest in cases
                }
                for method, access, nearest in cases:
                    if not nearest and (method, access, True) in checked:
                        np.testing.assert_allclose(
                            checked[(method, access, False)]["fingerprints"],
                            checked[(method, access, True)]["fingerprints"],
                            rtol=1e-12,
                            atol=1e-10,
                        )
                timings = {case: [] for case in cases}
                for repeat in range(args.repeats):
                    order = cases[repeat % len(cases) :] + cases[: repeat % len(cases)]
                    if repeat % 2:
                        order = order[::-1]
                    for method, access, nearest in order:
                        case = (method, access, nearest)
                        result = _run(
                            X,
                            queries,
                            window=window,
                            method=method,
                            validate=False,
                            query_mode=args.query_mode,
                            solver_access=access,
                            nearest=nearest,
                        )
                        np.testing.assert_allclose(
                            result["fingerprints"],
                            checked[case]["fingerprints"],
                            rtol=1e-12,
                            atol=1e-10,
                        )
                        timings[case].append(result)
                for method, access, nearest in cases:
                    case = (method, access, nearest)
                    fresh = timings.get(("fresh_factor", access, nearest))
                    cached = timings.get(("cached_factor", access, nearest))
                    estimator = timings.get((method, "estimator", nearest))
                    nearest_reference = timings.get((method, access, True))
                    result = {
                        name: checked[case][name]
                        for name in fields
                        if name in checked[case]
                    }
                    result.update(
                        {
                            name: median(r[name] for r in timings[case])
                            for name in ("update_ms", "solve_ms", "total_ms", "cpu_ms")
                        }
                    )
                    result.update(
                        assets=p,
                        window=window,
                        updates=args.updates,
                        queries=count,
                        rhs_columns=args.rhs_columns,
                        query_mode=args.query_mode,
                        solver_access=access,
                        method=method,
                        nearest=nearest,
                        checked_queries=access == "snapshot" or method == "inverse",
                        min_total_ms=min(r["total_ms"] for r in timings[case]),
                        max_total_ms=max(r["total_ms"] for r in timings[case]),
                        speedup_vs_fresh=median(r["total_ms"] for r in fresh)
                        / result["total_ms"]
                        if fresh is not None
                        else None,
                        speedup_vs_cached=median(r["total_ms"] for r in cached)
                        / result["total_ms"]
                        if cached is not None
                        else None,
                        speedup_vs_estimator=median(r["total_ms"] for r in estimator)
                        / result["total_ms"]
                        if estimator is not None
                        else None,
                        speedup_vs_nearest=median(
                            r["total_ms"] for r in nearest_reference
                        )
                        / result["total_ms"]
                        if nearest_reference is not None
                        else None,
                    )
                    writer.writerow(
                        {
                            name: f"{value:.6g}" if isinstance(value, float) else value
                            for name, value in result.items()
                        }
                    )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
