Incremental empirical moments
=============================

This benchmark suite covers public incremental moments and an integrated private
rolling-inverse prototype. ``EmpiricalMu`` and ``EmpiricalCovariance`` provide
``partial_fit``; optional Cholesky maintenance belongs to ``EmpiricalCovariance``.
``_RollingInverseCovariance`` reuses the same moment engine for experiments but is
not a public estimator or a new default. The private prototype and its safeguards
are described under "Guarded rolling inverse" below.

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
(experimental Sherman-Morrison updates). The inverse comparator uses the private
``_RollingInverseCovariance`` implementation and shares production moment
accumulation. It updates the raw precision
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


Guarded rolling inverse (private experiment)
-------------------------------------------

``_RollingInverseCovariance`` is a private experimental estimator, not an export
from ``skfolio.moments``. It replaces the older benchmark-only inverse subclass.
No ``store_precision`` option is added to the public estimators.

The prototype updates the raw weighted moment inverse and its log determinant,
including the mean-shift terms supplied by the existing empirical engine. It
rejects unsafe rank downdates, checks an estimated one-norm condition bound on
each candidate, audits the full inverse residual every 16 rank modifications,
and rebuilds after at most 128 modifications. These are experimental conservative
controls, not a universal stability guarantee. By default, inverse candidates
with condition bound above ``1e8`` or full residual infinity norm above ``1e-9``
are rejected. Rebuilds use Cholesky solves, not an additional generic inverse.

Warmup has no precision cache. Cholesky fallback now uses the same condition
limit and per-query residual checks; unsafe inference raises without adding an
implicit ridge. Covariance accumulation may continue and recover. Missing observations, structural exits,
re-entry and appended asset columns rebuild rather than reuse a complete-data
rank update. Snapshot checks prevent use of stale precision after a caller edits
``covariance_``. ``solve`` and finite-data ``score`` can use the inverse;
``mahalanobis`` retains its existing factor-based implementation.

Benchmark larger fixed-universe portfolios and repeated solves with::

    PYTHONPATH=src python benchmarks/benchmark_rolling_inverse.py \
        --assets 100 500 1000 --updates 80 --queries 1 32 --repeats 3

The default rolling window is ``max(252, 2 * n_assets)``. Each query has four
right-hand-side columns. All methods use identical input data and retain normal
covariance safety/repair checks. Four methods are compared:

* ``fresh_factor``: incremental moments, refactor for every solve.
* ``cached_factor``: incremental moments, one fresh factor per update, reused by
  all solves. This is the main practical baseline for repeated queries.
* ``rank_cholesky``: the existing maintained Cholesky option.
* ``inverse``: the guarded rolling-inverse prototype.

Update time, solve time and total time are separate columns. Speedups compare
against both fresh and cached factors; a speedup over repeated factorization alone
is not enough to justify a production inverse. An untimed validation pass compares
every query at every update with independently recomputed NumPy covariance and
SciPy Cholesky solves, including forward error and scaled residuals. Timed runs
check fingerprints against that validation pass outside timing. Initial fit,
validation, diagnostics and data generation are excluded; BLAS uses one thread,
method order rotates, and medians are reported. Do not run competing tests while
measuring performance.

The default 80 updates include precision rebuilding (128 rank changes are reached
in 64 ordinary centered row updates). They do not cover a full moment-buffer
refresh for the larger windows. To measure that cost as well, use at least one
full window of updates; a smaller complete-cycle run is::

    PYTHONPATH=src python benchmarks/benchmark_rolling_inverse.py \
        --assets 100 --updates 300 --queries 1 32 --repeats 3

Tests separately cover long rolling streams, weighted scale changes, loss and
recovery of rank, singular warmup, stale covariance, failed updates, missing data,
asset membership changes, and forced residual-audit/downdate failures. Neither
benchmark demonstrates a constrained ``MeanRisk`` speedup: its solver does not
consume the maintained inverse directly.

When the queries are independent and already available together, also measure
``--query-mode batched``. It sends all right-hand sides through one solve per
update, including for the cached-factor baseline. This separates inverse benefits
from avoidable per-call validation/cache-check overhead. Dependent sequential
queries cannot necessarily use this optimization. For example::

    PYTHONPATH=src python benchmarks/benchmark_rolling_inverse.py \
        --assets 100 500 1000 --updates 80 --queries 32 --query-mode batched --repeats 3

The benchmark also reports CPU time and the minimum/maximum total wall times
across repeats. Treat small median differences cautiously when repeat ranges
overlap or wall and CPU time disagree. Use ``--methods cached_factor inverse``
for a focused comparison without repeating the other two controls.

Private solver snapshots and dependent queries
---------------------------------------------

The inverse prototype also provides a private ``_solve_snapshot()`` experiment.
It owns read-only copies of the covariance and current precision or Cholesky
factor. Fallback factors are condition-screened; every actual solve is checked
per RHS against a relative infinity residual of 1e-9, including zero RHSs.
The snapshot deliberately solves that fixed covariance after the estimator is
updated or mutated: callers must obtain a new snapshot after each observation to
use the latest online estimate. The private inverse's ordinary ``solve()`` uses
the same query checks. Unsafe conditioning or residuals raise ``LinAlgError``;
no implicit ridge is introduced. Covariance accumulation can continue and recover.
The public ``EmpiricalCovariance`` inference policy is unchanged.
This is online moment estimation, not an online portfolio-allocation algorithm.

For complete-data streams, the inverse itself is updated with Sherman-Morrison
rank modifications, not recomputed at every observation. Initialization, periodic
refreshes and failed numerical checks rebuild it; masked/membership updates use
rebuilding rather than the complete-data formula. The surrounding covariance
validation still performs eigenvalue and Cholesky checks at each observation.
Periodic full residual audits and inverse rebuilds also have cubic cost. Therefore
the complete guarded pipeline is not an O(n_assets**2)-per-observation algorithm,
despite the quadratic rank-update kernel. Snapshot reuse changes solve overhead,
not that covariance-validation policy.

Compare both solver-access paths in one run so method/access order rotates::

    PYTHONPATH=src python benchmarks/benchmark_rolling_inverse.py \
        --assets 100 500 1000 --updates 80 --queries 32 --repeats 3 \
        --methods cached_factor inverse --solver-access estimator snapshot \
        --query-mode dependent

Each dependent RHS adds a bounded contribution from the previous solution, so
those calls cannot be batched. The benchmark takes a fresh snapshot after every
online update; its copy/validation cost is included in solve time. It compares
an inverse snapshot with an equally reusable Cholesky snapshot, not only with
ordinary repeated estimator calls. Every conditional solve is checked against
freshly recomputed rolling covariance outside timing. ``speedup_vs_cached`` uses
the same access mode; ``speedup_vs_estimator`` compares each method with its own
regular-call path. These query chains are a synthetic solve workload, not an
end-to-end MeanRisk speed measurement. Also retain the independent batched control.

Nearest-validation comparison
-----------------------------

Use ``--nearest true false`` to compare validation/repair settings on identical
complete-data streams, with cases rotated and their order reversed on alternate
repeats. ``true`` remains the default. For example::

    PYTHONPATH=src python benchmarks/benchmark_rolling_inverse.py \
        --assets 100 500 1000 --updates 64 --queries 32 --repeats 3 \
        --methods cached_factor rank_cholesky inverse --solver-access snapshot \
        --query-mode dependent --nearest true false

``cached_factor`` freshly factors each updated covariance once; ``rank_cholesky``
maintains its Cholesky factor using rank updates; ``inverse`` maintains the guarded
inverse. Each receives the same reusable snapshot interface. Snapshot copies and
validation, factor condition screening and actual-RHS residual checks count
toward solve time for all three snapshot methods. Ordinary Cholesky estimator
access still has its public behavior; ``checked_queries`` identifies which rows
use the stronger query policy. Report both update time and update-plus-solve
time, including CPU time and repeat spread.

The independent validation pass checks every covariance and solve against NumPy
batch covariance and SciPy solves before timing. Timed outputs are compared with
validated fingerprints outside timing, and fingerprints for the two nearest modes
are compared directly. ``max_covariance_error`` records the largest covariance
entry error; ``speedup_vs_nearest`` compares with the same method/access and
``nearest=True``. Existing comparator ratios always use the same nearest setting.

On these well-conditioned normal-data inputs both nearest settings should give
numerically equivalent results. ``nearest=False`` also disables repair, so this is
not evidence of equivalent behavior for indefinite pairwise covariance or rank
loss. Input validation, unsafe downdate rejection, inverse condition/residual checks
and scheduled rebuilds remain enabled. With 64 centered row updates the inverse
refresh is exercised; a 300-update / 252-window run also covers the longer Cholesky
refresh interval and the moment-window refresh. No production default is changed.

Nearest-disabled stability audit
--------------------------------

Run the independent stress audit before interpreting the nearest timing savings::

    PYTHONPATH=src python benchmarks/audit_rolling_inverse_stability.py \
        --output /tmp/rolling-inverse-stability.json

The correctness phase is untimed. It covers prescribed condition numbers,
exact duplicate assets, insufficient samples, weighted near-rank loss, disparate
variances, pairwise-indefinite covariance, rolling loss of rank and recovery,
and gradually worsening conditioning. It compares inverse, fresh Cholesky and
maintained Cholesky with both nearest settings. Static spectral cases also use
an independent 80-digit inverse of the represented covariance matrix.

The JSON records failures, not just finite solutions. In particular, rejecting
an inverse cache does not make its Cholesky fallback well-conditioned. A small
normwise backward error can coexist with a large identity/actual-RHS residual.
The private inverse now rejects unsafe fallback factors and actual solve
residuals. Alternative probe gates remain diagnostic only: a few residual probes
are not a full inverse certificate. Periodic full audits remain enabled.

A separate microbenchmark times candidate checks using prebuilt matrices and
factors; initial factorization is excluded from the LAPACK condition estimate.
``--skip-costs`` runs only the untimed audit. Former expected failures are now
ordinary regression tests: they require rejection of ill-conditioned inference
and a check on every returned solve. These are query guarantees, not a guarantee
that the cached inverse meets a full-matrix tolerance between audits. The private
experiment explicitly rejects unsafe inference; public validation and repair
defaults are unchanged.
