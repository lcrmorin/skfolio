"""Audit nearest=False without changing estimator policy; write local JSON evidence.

Correctness runs are untimed. The separate microbenchmark times only candidate
checks on already prepared matrices. Proposed gates are diagnostic only.
"""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import json
import platform
import warnings
from collections.abc import Iterator
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import scipy.linalg as sla
from threadpoolctl import threadpool_limits

from skfolio.exceptions import NonPositiveVarianceError
from skfolio.moments import EmpiricalCovariance
from skfolio.moments.covariance._rolling_inverse import _RollingInverseCovariance
from skfolio.typing import FloatArray


def factor_condition(factor: FloatArray, covariance: FloatArray) -> tuple[float, int]:
    """Estimate reciprocal condition using an existing lower factor, O(p²) work.

    This is not a PSD test or a proof that a stale/repaired factor matches the
    covariance. A production caller must know which matrix its factor represents.
    """
    rcond, info = sla.get_lapack_funcs("pocon", (factor,))(
        factor, np.linalg.norm(covariance, 1), uplo="L"
    )
    return float(rcond), int(info)


def residual_probes(
    covariance: FloatArray, precision: FloatArray, probes: FloatArray
) -> float:
    """Return relative RHS residuals in a few directions, not a full certificate."""
    error = covariance @ (precision @ probes) - probes
    return float(np.max(np.linalg.norm(error, axis=0) / np.linalg.norm(probes, axis=0)))


def cases(seed: int) -> Iterator[tuple[str, FloatArray, int, FloatArray | None]]:
    """Yield condition, missingness, sample-rank and rolling-transition cases."""
    rng = np.random.default_rng(seed)
    p, n = 8, 40
    rotation, _ = np.linalg.qr(rng.normal(size=(p, p)))
    for condition in (1e2, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16):
        q, _ = np.linalg.qr(np.vstack([np.eye(p), -np.eye(p)]))
        transform = np.diag(np.geomspace(1, condition**-0.5, p)) @ rotation.T
        X = np.sqrt(len(q) - 1) * q @ transform
        yield f"spectrum_{condition:.0e}", X, len(X), None
    X = rng.normal(size=(n, p))
    duplicate = X.copy()
    duplicate[:, -1] = duplicate[:, 0]
    yield "duplicate", duplicate, n, None
    yield "undersampled", X[:5], 5, None
    zero = X.copy()
    zero[:, -1] = 0
    yield "zero_variance", zero, n, None
    yield "variance_scales", X * np.geomspace(1, 1e-6, p), n, None
    weights = np.full(n, 1e-12)
    weights[:2] = 1
    yield "concentrated_weights", X, n, weights
    # Each pair has observations but the pairwise covariance is indefinite.
    pairwise = np.array(
        [
            [1, 1, np.nan],
            [-1, -1, np.nan],
            [1, np.nan, 1],
            [-1, np.nan, -1],
            [np.nan, 1, -1],
            [np.nan, -1, 1],
        ]
    )
    yield "pairwise_indefinite", pairwise, len(pairwise), None
    window = 24
    stream = rng.normal(size=(3 * window, p))
    stream[window : 2 * window, -1] = stream[window : 2 * window, 0]
    yield "rolling_rank_loss", stream, window, None
    stream = rng.normal(size=(4 * window, p))
    noise = np.geomspace(1e-1, 1e-8, 2 * window)
    stream[window : 3 * window, -1] = (
        stream[window : 3 * window, 0] + noise * stream[window : 3 * window, -1]
    )
    yield "rolling_condition_transition", stream, window, None


def decimal_inverse(matrix: FloatArray) -> FloatArray:
    """Independent 80-digit inverse of the exact float-valued matrix, untimed.

    This separates solve error from covariance-estimation error; it does not
    recover information already lost when the input covariance was rounded.
    """
    p = len(matrix)
    with localcontext() as context:
        context.prec = 80
        augmented = [
            [Decimal.from_float(float(value)) for value in row]
            + [Decimal(int(i == j)) for j in range(p)]
            for i, row in enumerate(matrix)
        ]
        for k in range(p):
            pivot = max(range(k, p), key=lambda i: abs(augmented[i][k]))
            augmented[k], augmented[pivot] = augmented[pivot], augmented[k]
            divisor = augmented[k][k]
            if not divisor:
                raise np.linalg.LinAlgError("Singular high-precision reference")
            augmented[k] = [value / divisor for value in augmented[k]]
            for i in range(p):
                if i != k:
                    multiplier = augmented[i][k]
                    augmented[i] = [
                        a - multiplier * b
                        for a, b in zip(augmented[i], augmented[k], strict=True)
                    ]
        return np.array([[float(value) for value in row[p:]] for row in augmented])


def reference_covariance(X: FloatArray, weights: FloatArray | None) -> FloatArray:
    """Compute batch moments independently, including pairwise missingness."""
    if np.isfinite(X).all():
        return np.cov(X, rowvar=False, aweights=weights)
    result = np.empty((X.shape[1], X.shape[1]))
    for i in range(len(result)):
        for j in range(len(result)):
            valid = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
            result[i, j] = np.cov(X[valid, i], X[valid, j])[0, 1]
    return result


def inspect(
    model: EmpiricalCovariance,
    reference: FloatArray,
    probes: FloatArray,
    *,
    probe_seed: int,
) -> dict:
    """Use full spectral/residual checks only outside measured code."""
    covariance = model.covariance_
    p = len(covariance)
    norm = np.linalg.norm(covariance, 1)
    values = np.linalg.eigvalsh(covariance)
    record = {
        "min_eigenvalue": float(values[0]),
        "condition_2": float(np.linalg.cond(covariance)),
        "covariance_reference_error": float(np.linalg.norm(covariance - reference, 1)),
        "precision_cached": getattr(model, "_precision", None) is not None,
        "action": getattr(model, "_last_inverse_action", "cholesky"),
    }
    # This gate's factorization is diagnostic, not proposed on each inverse update.
    try:
        raw_factor = sla.cholesky(covariance, lower=True)
        rcond, info = factor_condition(raw_factor, covariance)
        record.update(
            raw_cholesky_success=True,
            raw_rcond=rcond,
            proposed_raw_gate=info == 0 and rcond >= 1e-8,
        )
    except sla.LinAlgError:
        record.update(
            raw_cholesky_success=False, raw_rcond=0.0, proposed_raw_gate=False
        )
    try:
        actual = model.solve(np.eye(p))
    except (ValueError, np.linalg.LinAlgError, NonPositiveVarianceError) as error:
        record.update(solve_success=False, solve_error=str(error))
        if isinstance(model, _RollingInverseCovariance):
            try:
                model._solve_snapshot().solve(np.eye(p))
            except (ValueError, np.linalg.LinAlgError):
                record["snapshot_rejects"] = True
            else:
                raise AssertionError(
                    "Snapshot bypassed direct-solve rejection"
                ) from error
        return record
    record["solve_success"] = True
    record["worst_rhs_inf_residual"] = float(
        np.max(np.abs(covariance @ actual - np.eye(p)))
    )
    if isinstance(model, _RollingInverseCovariance):
        assert record["worst_rhs_inf_residual"] <= 1e-9
    record["solution_norm_1"] = float(np.linalg.norm(actual, 1))
    record["identity_residual_inf"] = float(
        np.linalg.norm(covariance @ actual - np.eye(p), np.inf)
    )
    record["scaled_backward_error"] = float(
        np.linalg.norm(covariance @ actual - np.eye(p), np.inf)
        / (np.linalg.norm(covariance, np.inf) * np.linalg.norm(actual, np.inf) + 1)
    )
    record["probe_residual"] = residual_probes(covariance, actual, probes)
    record["proposed_probe_gate"] = record["probe_residual"] <= 1e-9
    # A rotating continuous probe avoids repeatedly missing the same direction,
    # but still cannot certify all untested directions.
    record["rotating_probe_residual"] = residual_probes(
        covariance, actual, np.random.default_rng(probe_seed).normal(size=(p, 3))
    )
    record["proposed_rotating_probe_gate"] = record["rotating_probe_residual"] <= 1e-9
    # Identity columns are separate requested RHSs here. An actual query check
    # costs O(p² * n_rhs), and does not certify future right-hand sides.
    record["worst_rhs_residual"] = float(
        np.max(np.linalg.norm(covariance @ actual - np.eye(p), axis=0))
    )
    record["inverse_condition_proxy"] = float(norm * np.linalg.norm(actual, 1))
    record["proposed_condition_gate"] = record["inverse_condition_proxy"] <= 1e8
    if not record["precision_cached"]:
        factor = model._get_cholesky(covariance)
        effective = factor @ factor.T
        rcond, info = factor_condition(factor, effective)
        record.update(
            fallback_rcond=rcond,
            proposed_fallback_gate=info == 0 and rcond >= 1e-8,
            effective_matrix_error=float(
                np.linalg.norm(effective - covariance, 1) / norm
            ),
        )
    else:
        record["proposed_fallback_gate"] = None
    record["proposed_query_gate"] = (
        record["proposed_condition_gate"]
        if record["precision_cached"]
        else record["proposed_fallback_gate"]
    ) and record["worst_rhs_residual"] <= 1e-9
    # A direct solve comparison is meaningful only in a well-conditioned regime.
    if values[0] > 0 and record["condition_2"] < 1e7:
        expected = sla.solve(reference, np.eye(p), assume_a="sym")
        record["forward_error"] = float(
            np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        )
    if isinstance(model, _RollingInverseCovariance):
        snapshot = model._solve_snapshot()
        np.testing.assert_allclose(
            snapshot.solve(np.eye(p)), actual, rtol=1e-12, atol=1e-12
        )
        record["snapshot_matches"] = True
        record["precision_fallbacks"] = model.n_precision_fallbacks_
        record["precision_updates"] = model.n_precision_updates_
    return record


def audit(seeds: list[int]) -> list[dict]:
    """Collect failures rather than hiding them behind a passing parity assertion."""
    records = []
    for seed in seeds:
        for name, X, window, weights in cases(seed):
            p = X.shape[1]
            probes = np.random.default_rng(seed + 17).choice([-1.0, 1.0], size=(p, 3))
            for method in ("inverse", "fresh_cholesky", "rank_cholesky"):
                for nearest in (False, True):
                    if method == "inverse":
                        model = _RollingInverseCovariance(
                            window_size=window, nearest=nearest
                        )
                    else:
                        model = EmpiricalCovariance(
                            window_size=window,
                            nearest=nearest,
                            store_cholesky=method == "rank_cholesky",
                        )
                    for stop in range(window, len(X) + 1):
                        row: dict = dict(
                            seed=seed,
                            case=name,
                            method=method,
                            nearest=nearest,
                            stop=stop,
                        )
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            try:
                                if stop == window:
                                    model.fit(
                                        X[:stop],
                                        sample_weight=None
                                        if weights is None
                                        else weights[:stop],
                                    )
                                else:
                                    model.partial_fit(X[stop - 1 : stop])
                                reference = reference_covariance(
                                    X[stop - window : stop], weights
                                )
                                row.update(
                                    inspect(
                                        model,
                                        reference,
                                        probes,
                                        probe_seed=seed * 1000 + stop,
                                    )
                                )
                            except (
                                ValueError,
                                np.linalg.LinAlgError,
                                NonPositiveVarianceError,
                            ) as error:
                                row.update(fit_or_audit_error=str(error))
                        if (
                            method == "inverse"
                            and not nearest
                            and name.startswith("spectrum_")
                            and row.get("solve_success")
                        ):
                            oracle = decimal_inverse(model.covariance_)
                            actual = model.solve(np.eye(p))
                            row["decimal_reference_relative_error"] = float(
                                np.linalg.norm(actual - oracle) / np.linalg.norm(oracle)
                            )
                        row["warnings"] = sorted({str(w.message) for w in caught})
                        records.append(row)
                        if "fit_or_audit_error" in row:
                            break
    return records


def prepared_checks(
    p: int,
) -> tuple[dict, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Prepare matrices outside timing and bind callbacks to this asset count."""
    rng = np.random.default_rng(105)
    X = rng.normal(size=(2 * p, p))
    covariance = np.cov(X, rowvar=False)
    factor = sla.cholesky(covariance, lower=True)
    inverse = sla.cho_solve((factor, True), np.eye(p))
    probes = rng.choice([-1.0, 1.0], size=(p, 3))
    solution = inverse @ probes[:, :1]
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / scale[:, None] / scale[None, :]

    def shared_checks() -> None:
        sla.cholesky(covariance, lower=True)
        np.linalg.eigvalsh(correlation)
        np.linalg.eigvalsh(covariance)

    checks = {
        "condition_proxy": lambda: (
            np.linalg.norm(covariance, 1) * np.linalg.norm(inverse, 1)
        ),
        "pocon_existing_factor": lambda: factor_condition(factor, covariance),
        "three_residual_probes": lambda: residual_probes(covariance, inverse, probes),
        "one_rhs_residual": lambda: covariance @ solution - probes[:, :1],
        "full_inverse_audit": lambda: covariance @ inverse - np.eye(p),
        "shared_cholesky_two_eigen_checks": shared_checks,
    }
    return checks, covariance, factor, inverse, probes


def check_costs(assets: list[int], repeats: int) -> list[dict]:
    """Time checks alone on prebuilt SPD matrices; no scientific audit in timing."""
    rows = []
    for p in assets:
        checks, covariance, factor, inverse, probes = prepared_checks(p)
        timings = {name: [] for name in checks}
        for fn in checks.values():
            fn()
        for repeat in range(repeats):
            order = list(checks)
            if repeat % 2:
                order.reverse()
            for name in order:
                start = perf_counter()
                checks[name]()
                timings[name].append((perf_counter() - start) * 1000)
        for name, values in timings.items():
            rows.append(
                dict(
                    assets=p,
                    check=name,
                    median_ms=median(values),
                    min_ms=min(values),
                    max_ms=max(values),
                )
            )
        # Reference checks outside timing.
        assert factor_condition(factor, covariance)[0] > 1e-8
        assert residual_probes(covariance, inverse, probes) < 1e-9
    return rows


def main() -> None:
    """Write audit records and candidate-check timings without changing the model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[25, 51, 105])
    parser.add_argument("--assets", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--skip-costs", action="store_true", help="Run only untimed diagnostics"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        records = audit(args.seeds)
        costs = [] if args.skip_costs else check_costs(args.assets, args.repeats)
    result = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        seeds=args.seeds,
        blas_threads=1,
        records=records,
        check_costs=costs,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Saved {len(records)} untimed states and {len(costs)} check timings to {args.output}"
    )


if __name__ == "__main__":
    main()
