"""Compare incremental empirical moments with repeated batch fits.

Run from the repository root with ``PYTHONPATH=src python
benchmarks/benchmark_incremental_empirical.py``. Results are CSV on stdout;
versions, configuration and numerical error are included. No files are modified.
"""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import csv
import platform
import sys
from statistics import median
from time import perf_counter

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.typing import FloatArray


def _run(
    X: FloatArray,
    *,
    estimator: type[EmpiricalMu] | type[EmpiricalCovariance],
    window: int | None,
    warmup: int,
    block_size: int,
    incremental: bool,
    nearest: bool,
) -> tuple[float, FloatArray]:
    """Time updates after an untimed warmup, returning the final estimate."""
    if estimator is EmpiricalMu:
        model = EmpiricalMu(window_size=window)
    else:
        model = EmpiricalCovariance(window_size=window, nearest=nearest)
    model.fit(X[:warmup])
    start_time = perf_counter()
    for start in range(warmup, len(X), block_size):
        stop = min(start + block_size, len(X))
        if incremental:
            model.partial_fit(X[start:stop])
        else:
            # Avoid charging the batch path for scanning expired observations.
            first = max(0, stop - window) if window is not None else 0
            model.fit(X[first:stop])
    elapsed = perf_counter() - start_time
    result = model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
    return elapsed, result.copy()


def main() -> None:
    """Run paired, single-BLAS-thread benchmarks with numerical parity checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=int, nargs="+", default=[20, 100])
    parser.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=[0, 252, 1260],
        help="Zero means expanding history.",
    )
    parser.add_argument(
        "--warmup", type=int, default=1260, help="Initial history for expanding cases."
    )
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=105)
    parser.add_argument(
        "--no-nearest",
        action="store_true",
        help="Disable covariance positive-definite checks/repair.",
    )
    args = parser.parse_args()
    if (
        min([*args.assets, args.warmup, args.updates, args.block_size, args.repeats])
        < 1
        or min(args.windows) < 0
    ):
        parser.error("Sizes must be positive; windows may also be zero.")
    if min([w for w in args.windows if w] + [args.warmup]) < 2:
        parser.error("Use at least two observations for covariance estimation.")
    print(
        f"# Python {platform.python_version()}, NumPy {np.__version__}, "
        f"scikit-learn {sklearn.__version__}, platform {platform.platform()}"
    )
    print(f"# {vars(args)}, BLAS threads=1; timings exclude initial fit")
    fields = [
        "estimator",
        "assets",
        "window",
        "block_size",
        "updates",
        "batch_ms",
        "online_ms",
        "speedup",
        "max_absolute_error",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    with threadpool_limits(limits=1, user_api="blas"):
        for n_assets in args.assets:
            for size in args.windows:
                window = size or None
                warmup = window or args.warmup
                X = np.random.default_rng(args.seed).normal(
                    scale=0.01, size=(warmup + args.updates * args.block_size, n_assets)
                )
                for estimator in [EmpiricalMu, EmpiricalCovariance]:
                    kwargs = dict(
                        estimator=estimator,
                        window=window,
                        warmup=warmup,
                        block_size=args.block_size,
                        nearest=not args.no_nearest,
                    )
                    # Untimed runs exercise both code paths before measurement.
                    _, batch_result = _run(X, incremental=False, **kwargs)
                    _, online_result = _run(X, incremental=True, **kwargs)
                    np.testing.assert_allclose(
                        online_result, batch_result, rtol=1e-10, atol=1e-13
                    )
                    times: dict[bool, list[float]] = {False: [], True: []}
                    for repeat in range(args.repeats):
                        # Alternate the order to reduce systematic timing bias.
                        order = [False, True] if repeat % 2 == 0 else [True, False]
                        for incremental in order:
                            elapsed, result = _run(X, incremental=incremental, **kwargs)
                            np.testing.assert_allclose(
                                result, batch_result, rtol=1e-10, atol=1e-13
                            )
                            times[incremental].append(elapsed)
                    batch_time, online_time = median(times[False]), median(times[True])
                    writer.writerow(
                        dict(
                            estimator=estimator.__name__,
                            assets=n_assets,
                            window=window or "expanding",
                            block_size=args.block_size,
                            updates=args.updates,
                            batch_ms=f"{batch_time * 1000:.3f}",
                            online_ms=f"{online_time * 1000:.3f}",
                            speedup=f"{batch_time / online_time:.3f}",
                            max_absolute_error=f"{np.max(np.abs(online_result - batch_result)):.3e}",
                        )
                    )
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
