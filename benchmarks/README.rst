Incremental empirical moments
=============================

From the repository root, using the development environment::

    PYTHONPATH=src python benchmarks/benchmark_incremental_empirical.py
    PYTHONPATH=src python benchmarks/benchmark_incremental_empirical.py --block-size 21
    PYTHONPATH=src python benchmarks/benchmark_incremental_empirical.py --no-nearest

The benchmark compares repeated ``fit`` with ``partial_fit`` for the same
chronological observations. It covers expanding history and rolling windows,
20 and 100 assets, both mean and covariance, and row or block updates.
For rolling batch fits, expired rows are sliced out before timing their input
validation, avoiding an artificial advantage for the incremental method.

Both paths are warmed up, the initial fit is excluded, measurement order is
alternated, and the reported times are medians over repeated runs. NumPy/BLAS
is limited to one thread. CSV output includes configuration, versions, timings,
speedup (batch time divided by incremental time) and maximum final numerical
error. Numerical parity is checked for every timed run, outside its timing.
The unit tests additionally check every intermediate prefix.

Use enough updates to include covariance's periodic window refreshes (at least
``window_size / block_size`` updates; the default is 1500).
Small windows can be slower online because Python dispatch and state updates
cost more than recomputing a small matrix. Positive-definite checks and repairs
also remain part of the estimator cost; ``--no-nearest`` separates their impact.
No fixed speed threshold is suitable for CI. This measures estimator updates,
not full prior history storage or portfolio optimization.

Comparison with unchanged upstream
----------------------------------

Use a separate, unchanged upstream checkout to measure the benefit against the
code users currently run, rather than only against this branch's batch path::

    PYTHONPATH=src python benchmarks/benchmark_incremental_empirical.py \
        --upstream-root /path/to/upstream-checkout --updates 1500 --repeats 3

Each checkout runs in an isolated Python process with the same interpreter and
installed dependencies. The source revisions are printed. Measurement order
alternates between checkouts; process startup, imports and warmup are excluded.
Final moments are compared across revisions as well as across batch/online paths.
Use an unchanged upstream checkout and avoid concurrent tests or other benchmarks.

``upstream_speedup`` is upstream batch time divided by incremental time; above
one favors incremental updates. ``batch_over_upstream`` is the new batch time
divided by upstream batch time; above one indicates a batch regression. The
ordinary ``speedup`` column compares batch and online within the current branch.
These are medians, not fixed performance guarantees. Report regressions as well
as improvements, particularly for small windows where validation and buffering
can cost more than recomputing a mean.


Update plus inference
---------------------

The companion benchmark measures the combined cost of updating moments and using
them. Its default workflows are Gaussian scoring and a linear solve for the
unconstrained, fully invested minimum-variance portfolio::

    PYTHONPATH=src python benchmarks/benchmark_incremental_inference.py
    PYTHONPATH=src python benchmarks/benchmark_incremental_inference.py --workflows mean_risk

The second command includes the prior and the actual constrained MeanRisk solver.
It keeps scenario history bounded so growing storage does not hide the moment
cost. It uses the same window and observations for batch and incremental paths.
The default 300 updates cover a full 252-row rolling refresh. For other windows,
increase the update count accordingly. Every output, not only the final weights,
is compared outside the timed interval. Measurement order alternates; each method
is warmed up, and BLAS uses one thread. Timing includes validation and the default
positive-definite checks/repair.

Methods are ``batch`` (full recomputation), ``moments`` (incremental moments with
fresh inference factors), ``cholesky`` (maintained factors), and ``inverse``
(experimental Sherman-Morrison updates). The inverse comparator shares production
moment accumulation but is private to the benchmark. It updates the raw precision
and log determinant, rebuilds on unstable removals/repair and periodically, and is
not offered as a supported covariance estimator. It does not expose a factor for
constrained optimization, so it is only compared on scoring and linear solves.
Stress checks run first, covering a near-collinear rolling dataset, singular
warmup and rank-deficient downdates. They check condition-aware forward error and
scaled residuals; timing comparisons use well-conditioned data with stricter
agreement checks.

Do not infer a general speed advantage from the rank-update complexity alone.
BLAS factorization can outperform Python rank updates at modest asset counts,
and the constrained solver may dominate total time. ``store_cholesky=False``
therefore remains the production default. Cached factors are useful when reused
for multiple inference operations, but the measured end-to-end benefit depends
on workload, dimensions and hardware.
