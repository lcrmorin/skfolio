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
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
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


def _checkout_run(
    args: argparse.Namespace,
    root: Path,
    *,
    batch_only: bool,
) -> tuple[dict[tuple[str, str, str], dict[str, str]], dict[str, list]]:
    """Run unchanged upstream estimators in an isolated Python import process."""
    with tempfile.TemporaryDirectory(prefix="skfolio-moment-benchmark-") as directory:
        results_file = Path(directory) / "results.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--assets",
            *map(str, args.assets),
            "--windows",
            *map(str, args.windows),
            "--warmup",
            str(args.warmup),
            "--updates",
            str(args.updates),
            "--block-size",
            str(args.block_size),
            "--repeats",
            "1",
            "--seed",
            str(args.seed),
            "--results-file",
            str(results_file),
        ]
        if batch_only:
            command.append("--batch-only")
        if args.no_nearest:
            command.append("--no-nearest")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        result = subprocess.run(
            command,
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        rows = csv.DictReader(
            io.StringIO(
                "\n".join(
                    line
                    for line in result.stdout.splitlines()
                    if not line.startswith("#")
                )
            )
        )
        timings = {
            (row["estimator"], row["assets"], row["window"]): row for row in rows
        }
        references = json.loads(results_file.read_text())
    return timings, references


def _compare_checkouts(args: argparse.Namespace) -> None:
    """Alternate isolated checkouts and compare both speed and final moments."""
    roots = {
        "upstream": args.upstream_root.resolve(),
        "current": Path(__file__).resolve().parents[1],
    }
    for name, root in roots.items():
        if not (root / "src/skfolio").is_dir():
            raise ValueError(f"Not a skfolio checkout: {root}")
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        print(f"# {name}: {root}, revision={revision}", flush=True)
    runs = {"upstream": [], "current": []}
    reference = None
    errors = {}
    for repeat in range(args.repeats):
        order = ["upstream", "current"] if repeat % 2 == 0 else ["current", "upstream"]
        for name in order:
            timings, outputs = _checkout_run(
                args, roots[name], batch_only=name == "upstream"
            )
            if reference is None:
                reference = outputs
            for key, values in outputs.items():
                values, expected = np.asarray(values), np.asarray(reference[key])
                np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-13)
                errors[key] = max(
                    errors.get(key, 0.0), float(np.max(np.abs(values - expected)))
                )
            runs[name].append(timings)
        print(f"# Completed paired repeat {repeat + 1}/{args.repeats}", flush=True)
    rows = []
    for key, template in runs["current"][0].items():
        row = template.copy()
        batch = median(float(run[key]["batch_ms"]) for run in runs["current"])
        online = median(float(run[key]["online_ms"]) for run in runs["current"])
        upstream = median(float(run[key]["batch_ms"]) for run in runs["upstream"])
        row.update(
            batch_ms=f"{batch:.3f}",
            online_ms=f"{online:.3f}",
            speedup=f"{batch / online:.3f}",
            upstream_batch_ms=f"{upstream:.3f}",
            upstream_speedup=f"{upstream / online:.3f}",
            batch_over_upstream=f"{batch / upstream:.3f}",
            max_upstream_error=f"{errors[':'.join(key)]:.3e}",
        )
        row["max_absolute_error"] = (
            f"{max(float(run[key]['max_absolute_error']) for run in runs['current']):.3e}"
        )
        rows.append(row)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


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
    parser.add_argument(
        "--upstream-root",
        type=Path,
        help="Unchanged upstream checkout for an independent batch baseline.",
    )
    parser.add_argument("--batch-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--results-file", type=Path, help=argparse.SUPPRESS)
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
    if args.upstream_root is not None:
        _compare_checkouts(args)
        return
    results = {}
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
                    if args.batch_only:
                        online_result = batch_result
                    else:
                        _, online_result = _run(X, incremental=True, **kwargs)
                    key = (
                        estimator.__name__,
                        str(n_assets),
                        str(window or "expanding"),
                    )
                    result_key = ":".join(key)
                    results[result_key] = batch_result.tolist()
                    np.testing.assert_allclose(
                        online_result, batch_result, rtol=1e-10, atol=1e-13
                    )
                    times: dict[bool, list[float]] = {False: [], True: []}
                    for repeat in range(args.repeats):
                        # Alternate the order to reduce systematic timing bias.
                        order = [False, True] if repeat % 2 == 0 else [True, False]
                        if args.batch_only:
                            order = [False]
                        for incremental in order:
                            elapsed, result = _run(X, incremental=incremental, **kwargs)
                            np.testing.assert_allclose(
                                result, batch_result, rtol=1e-10, atol=1e-13
                            )
                            times[incremental].append(elapsed)
                    batch_time = median(times[False])
                    online_time = median(times[True]) if times[True] else None
                    writer.writerow(
                        dict(
                            estimator=estimator.__name__,
                            assets=n_assets,
                            window=window or "expanding",
                            block_size=args.block_size,
                            updates=args.updates,
                            batch_ms=f"{batch_time * 1000:.3f}",
                            online_ms=f"{online_time * 1000:.3f}"
                            if online_time is not None
                            else "",
                            speedup=f"{batch_time / online_time:.3f}"
                            if online_time is not None
                            else "",
                            max_absolute_error=f"{np.max(np.abs(online_result - batch_result)):.3e}",
                        )
                    )
                    sys.stdout.flush()
    if args.results_file is not None:
        args.results_file.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
