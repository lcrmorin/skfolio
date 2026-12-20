"""Nearest=False safeguards and explicit reproductions of proposed safety gaps.

Strict xfails document missing stronger guarantees, not passing correctness tests.
No new production policy is introduced by this diagnostic follow-up.
"""

import numpy as np
import pytest
import scipy.linalg as sla

from skfolio.moments.covariance._rolling_inverse import _RollingInverseCovariance


def condition_estimate(covariance, factor):
    rcond, info = sla.get_lapack_funcs("pocon", (factor,))(
        factor, np.linalg.norm(covariance, 1), uplo="L"
    )
    assert info == 0
    return rcond


@pytest.mark.parametrize("seed", [25, 51, 105])
@pytest.mark.parametrize("noise", [1e-2, 1e-4, 1e-6, 0.0])
def test_inverse_condition_guard_and_fallback_screen(seed, noise):
    X = np.random.default_rng(seed).normal(size=(50, 5))
    X[:, -1] = X[:, 0] + noise * X[:, -1]
    model = _RollingInverseCovariance(nearest=False)
    model.fit(X)
    if noise == 1e-2:
        assert model._precision is not None
        expected = sla.solve(model.covariance_, np.eye(5), assume_a="pos")
        np.testing.assert_allclose(
            model.solve(np.eye(5)), expected, rtol=1e-9, atol=1e-9
        )
    else:
        assert model._precision is None
        assert model.n_precision_fallbacks_ == 1
        factor = model._get_cholesky(model.covariance_)
        # The existing fallback still needs a gate: even the actual matrix it
        # factors (including any ridge) violates the cache's condition limit.
        effective = factor @ factor.T
        assert condition_estimate(effective, factor) < 1 / model.max_condition


@pytest.mark.parametrize("seed", [25, 51, 105])
def test_nearest_false_rolling_rank_loss_rejects_inverse_and_recovers(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(72, 8))
    X[24:48, -1] = X[24:48, 0]
    model = _RollingInverseCovariance(nearest=False, window_size=24)
    model.fit(X[:24])
    for i in range(24, len(X)):
        model.partial_fit(X[i : i + 1])
        if i == 47:
            assert model._precision is None
            assert model.n_precision_fallbacks_ > 0
        if i >= 60:
            reference = np.cov(X[i - 23 : i + 1], rowvar=False)
            np.testing.assert_allclose(
                model.solve(np.eye(8)),
                np.linalg.solve(reference, np.eye(8)),
                rtol=1e-10,
                atol=1e-10,
            )
    assert model._precision is not None


@pytest.mark.xfail(
    strict=True, reason="Fallback does not enforce the inverse condition cap"
)
@pytest.mark.parametrize("noise", [1e-6, 0.0])
def test_proposed_condition_limit_also_applies_to_fallback(noise):
    X = np.random.default_rng(25).normal(size=(50, 5))
    X[:, -1] = X[:, 0] + noise * X[:, -1]
    model = _RollingInverseCovariance(nearest=False)
    model.fit(X)
    try:
        model.solve(np.eye(5))
    except (ValueError, np.linalg.LinAlgError):
        return  # Explicit rejection would satisfy this proposed policy.
    factor = model._get_cholesky(model.covariance_)
    assert condition_estimate(factor @ factor.T, factor) >= 1 / model.max_condition


@pytest.mark.xfail(
    strict=True, reason="A cached inverse can drift between periodic audits"
)
def test_proposed_residual_limit_between_audits():
    rng = np.random.default_rng(25)
    X = rng.normal(size=(96, 8))
    X[24:72, -1] = X[24:72, 0] + np.geomspace(1e-1, 1e-8, 48) * X[24:72, -1]
    model = _RollingInverseCovariance(nearest=False, window_size=24)
    model.fit(X[:24])
    for i in range(24, len(X)):
        model.partial_fit(X[i : i + 1])
        if model._precision is not None:
            residual = np.linalg.norm(
                model.covariance_ @ model._precision - np.eye(8), np.inf
            )
            assert residual <= 1e-9


def test_few_probes_cannot_replace_full_inverse_audits():
    rng = np.random.default_rng(12)
    probes = rng.normal(size=(8, 3))
    direction = sla.null_space(probes.T)[:, 0]
    precision = np.eye(8) + 1e-3 * np.outer(direction, direction)
    np.testing.assert_allclose(precision @ probes, probes, rtol=0, atol=1e-14)
    assert np.linalg.norm(precision - np.eye(8), np.inf) > 1e-4
    # A condition proxy also cannot detect the wrong action in this direction.
    assert np.linalg.norm(precision, 1) < 1e8
