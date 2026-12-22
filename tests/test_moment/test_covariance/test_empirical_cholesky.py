"""Factor modifications, downstream reuse and safe rebuilds."""

import numpy as np
import pytest

from skfolio.moments import EmpiricalCovariance
from skfolio.moments._cholesky import _cholesky_modify
from skfolio.optimization import MeanRisk
from skfolio.prior import EmpiricalPrior


@pytest.mark.parametrize("subtract", [False, True])
def test_rank_one_modification(subtract):
    rng = np.random.default_rng(16)
    A = rng.normal(size=(8, 8))
    matrix = A @ A.T + np.eye(8)
    vector = rng.normal(scale=0.1, size=8)
    factor = np.linalg.cholesky(matrix)
    before = factor.copy()
    modified = _cholesky_modify(factor, vector, subtract=subtract)
    expected = matrix + (-1 if subtract else 1) * np.outer(vector, vector)
    np.testing.assert_allclose(modified @ modified.T, expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(factor, before)


def test_singular_downdate_rejected():
    with pytest.raises(np.linalg.LinAlgError, match="downdate"):
        _cholesky_modify(np.eye(2), np.array([1.0, 0.0]), subtract=True)


@pytest.mark.parametrize("window", [None, 31])
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("chunk", [1, 7, 40])
def test_factors_scores_and_solves_match_batch(window, centered, chunk):
    X = np.random.default_rng(8).normal(size=(140, 5))
    model = EmpiricalCovariance(
        window_size=window, assume_centered=centered, store_cholesky=True
    ).fit(X[:30])
    Y = X[:3]
    for start in range(30, len(X), chunk):
        stop = min(start + chunk, len(X))
        model.partial_fit(X[start:stop])
        ref = EmpiricalCovariance(window_size=window, assume_centered=centered).fit(
            X[:stop]
        )
        np.testing.assert_allclose(
            model.cholesky_ @ model.cholesky_.T,
            model.covariance_,
            rtol=1e-12,
            atol=1e-13,
        )
        np.testing.assert_allclose(model.score(Y), ref.score(Y), rtol=1e-12)
        np.testing.assert_allclose(model.mahalanobis(Y), ref.mahalanobis(Y), rtol=1e-12)
        np.testing.assert_allclose(
            model.solve(np.eye(5)),
            np.linalg.inv(ref.covariance_),
            rtol=1e-11,
            atol=1e-12,
        )
    assert not model.cholesky_.flags.writeable
    if window is None or chunk < window:
        assert model._factor_updates > 0


def test_warmup_and_repair_rebuild():
    X = np.random.default_rng(2).normal(size=(30, 5))
    model = EmpiricalCovariance(store_cholesky=True).partial_fit(X[:1])
    assert model.cholesky_ is None
    with pytest.warns(UserWarning):
        model.partial_fit(X[1:3])
    np.testing.assert_allclose(
        model.cholesky_ @ model.cholesky_.T, model.covariance_, atol=1e-12
    )
    model.partial_fit(X[3:])
    ref = EmpiricalCovariance().fit(X)
    np.testing.assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
    np.testing.assert_allclose(
        model.solve(np.ones(5)),
        np.linalg.solve(ref.covariance_, np.ones(5)),
        atol=1e-12,
    )


def test_failed_update_rebuild_and_mutable_covariance(monkeypatch):
    X = np.random.default_rng(4).normal(size=(40, 4))
    model = EmpiricalCovariance(store_cholesky=True).fit(X[:30])

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("forced downdate failure")

    monkeypatch.setattr(
        "skfolio.moments.covariance._empirical_covariance._cholesky_modify", fail
    )
    model.partial_fit(X[30:31])
    np.testing.assert_allclose(
        model.cholesky_ @ model.cholesky_.T, model.covariance_, atol=1e-13
    )
    model.covariance_ *= 2
    np.testing.assert_allclose(
        model.solve(np.ones(4)),
        np.linalg.solve(model.covariance_, np.ones(4)),
        atol=1e-12,
    )


def test_cached_inference_does_not_factor_again(monkeypatch):
    X = np.random.default_rng(4).normal(size=(40, 4))
    model = EmpiricalCovariance(store_cholesky=True).fit(X)

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected factorization")

    monkeypatch.setattr("skfolio.moments.covariance._base.safe_cholesky", fail)
    assert np.isfinite(model.score(X))
    assert np.isfinite(model.mahalanobis(X)).all()
    assert np.isfinite(model.solve(np.ones(4))).all()


def test_prior_reuses_factor_and_old_distribution_stays_valid(monkeypatch):
    X = np.random.default_rng(10).normal(scale=0.01, size=(80, 4))
    prior = EmpiricalPrior(
        covariance_estimator=EmpiricalCovariance(store_cholesky=True)
    ).fit(X[:40])
    original = prior.return_distribution_

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected factorization")

    monkeypatch.setattr("skfolio.prior._model._return_distribution.safe_cholesky", fail)
    factor = original.covariance_sqrt.components[0]
    prior.partial_fit(X[40:])
    np.testing.assert_allclose(factor @ factor.T, original.covariance, atol=1e-15)
    new = prior.return_distribution_
    np.testing.assert_allclose(
        new.covariance_sqrt.components[0] @ new.covariance_sqrt.components[0].T,
        new.covariance,
        atol=1e-15,
    )
    optimized = MeanRisk(
        prior_estimator=EmpiricalPrior(
            covariance_estimator=EmpiricalCovariance(store_cholesky=True)
        )
    ).fit(X)
    assert np.isfinite(optimized.weights_).all()


def test_invalid_rhs_and_warmup_solve():
    model = EmpiricalCovariance(store_cholesky=True).partial_fit([[1, 2]])
    with pytest.raises(ValueError, match="finite"):
        model.solve([1, 1])
    with pytest.raises(ValueError, match="row"):
        model.solve([1])


def test_expanding_factor_periodic_refresh():
    X = np.random.default_rng(16).normal(size=(600, 3))
    model = EmpiricalCovariance(store_cholesky=True).fit(X[:30])
    for row in X[30:]:
        model.partial_fit(row[None, :])
    assert model._factor_rebuilds >= 3
    np.testing.assert_allclose(
        model.cholesky_ @ model.cholesky_.T,
        np.cov(X, rowvar=False),
        rtol=1e-12,
        atol=1e-13,
    )


def test_ill_conditioned_rolling_solves_have_small_backward_error():
    rng = np.random.default_rng(18)
    X = rng.normal(size=(350, 4))
    X[:, -1] = X[:, 0] + 1e-3 * X[:, -1]
    model = EmpiricalCovariance(window_size=31, store_cholesky=True).fit(X[:31])
    for stop in range(32, len(X) + 1):
        model.partial_fit(X[stop - 1 : stop])
        solution = model.solve(np.ones(4))
        scale = np.linalg.norm(model.covariance_) * np.linalg.norm(solution) + 2
        residual = np.linalg.norm(model.covariance_ @ solution - np.ones(4)) / scale
        assert residual < 1e-12
        np.testing.assert_allclose(
            model.cholesky_ @ model.cholesky_.T,
            np.cov(X[stop - 31 : stop], rowvar=False),
            rtol=1e-12,
            atol=1e-13,
        )


def test_large_block_rebuilds_instead_of_accumulating_rank_error(monkeypatch):
    X = np.random.default_rng(116).normal(size=(340, 4))
    model = EmpiricalCovariance(store_cholesky=True).fit(X[:30])

    def fail(*args, **kwargs):
        raise AssertionError("A large block should rebuild the factor directly")

    monkeypatch.setattr(
        "skfolio.moments.covariance._empirical_covariance._cholesky_modify", fail
    )
    model.partial_fit(X[30:])
    assert model._factor_updates_since_rebuild == 0
    np.testing.assert_allclose(
        model.cholesky_ @ model.cholesky_.T,
        np.cov(X, rowvar=False),
        rtol=1e-12,
        atol=1e-13,
    )
