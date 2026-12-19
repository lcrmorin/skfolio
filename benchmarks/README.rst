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
