"""Weighted streaming moments preserve relative mass across calls and windows."""

import numpy as np
import pytest
from sklearn import config_context

from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.prior import EmpiricalPrior


@pytest.mark.parametrize("window", [None, 19])
@pytest.mark.parametrize("chunk", [1, 7, 30])
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("centered", [False, True])
def test_weighted_prefixes(window, chunk, scale, centered):
    rng = np.random.default_rng(16)
    X = rng.normal(size=(90, 4))
    weights = rng.uniform(0.2, 2, size=len(X))
    weights[::7] = 0
    weights *= scale
    mu = EmpiricalMu(window_size=window).fit(X[:20], sample_weight=weights[:20])
    cov = EmpiricalCovariance(
        window_size=window, assume_centered=centered, store_cholesky=True
    ).fit(X[:20], sample_weight=weights[:20])
    for start in range(20, len(X), chunk):
        stop = min(start + chunk, len(X))
        mu.partial_fit(X[start:stop], sample_weight=weights[start:stop])
        cov.partial_fit(X[start:stop], sample_weight=weights[start:stop])
        first = max(0, stop - window) if window else 0
        data = X[first:stop]
        w = weights[first:stop] / np.max(weights[first:stop])
        expected_mu = np.average(data, axis=0, weights=w)
        location = np.zeros(4) if centered else expected_mu
        deviations = data - location
        expected_cov = (deviations.T * w) @ deviations / (w.sum() - (w @ w) / w.sum())
        np.testing.assert_allclose(mu.mu_, expected_mu, atol=1e-13)
        np.testing.assert_allclose(
            cov.covariance_, expected_cov, rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            cov.cholesky_ @ cov.cholesky_.T, expected_cov, rtol=1e-11, atol=1e-12
        )


@pytest.mark.parametrize("estimator", [EmpiricalMu, EmpiricalCovariance])
def test_zero_weight_windows_and_recovery(estimator):
    X = np.random.default_rng(15).normal(size=(12, 3))
    model = estimator(window_size=4).fit(X[:4])
    model.partial_fit(X[4:8], sample_weight=np.zeros(4))
    result = model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
    assert np.isnan(result).all()
    model.partial_fit(X[8:])
    ref = estimator(window_size=4).fit(X[8:])
    result = model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
    expected = ref.mu_ if isinstance(ref, EmpiricalMu) else ref.covariance_
    np.testing.assert_allclose(result, expected, atol=1e-13)


@pytest.mark.parametrize("estimator", [EmpiricalMu, EmpiricalCovariance])
def test_departing_dominant_weight_and_invalid_update(estimator):
    X = np.random.default_rng(18).normal(size=(12, 3))
    weights = np.array([1e100, *np.ones(11)])
    model = estimator(window_size=5).partial_fit(X[:5], sample_weight=weights[:5])
    with pytest.raises(ValueError):
        model.partial_fit(X[5:6], sample_weight=[-1])
    assert model.n_samples_seen_ == 5
    model.partial_fit(X[5:6], sample_weight=weights[5:6])
    ref = estimator(window_size=5).fit(X[1:6])
    result = model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
    expected = ref.mu_ if isinstance(ref, EmpiricalMu) else ref.covariance_
    np.testing.assert_allclose(result, expected, atol=1e-13)


def test_weight_scale_changes_and_zero_weight_start():
    X = np.random.default_rng(17).normal(size=(30, 3))
    weights = np.r_[np.zeros(2), np.ones(8), np.full(10, 4.0), np.full(10, 2.0)]
    model = EmpiricalCovariance(store_cholesky=True).partial_fit(
        X[:2], sample_weight=weights[:2]
    )
    assert np.isnan(model.covariance_).all()
    for i in range(2, len(X)):
        model.partial_fit(X[i : i + 1], sample_weight=weights[i : i + 1])
    ref = EmpiricalCovariance().fit(X, sample_weight=weights)
    np.testing.assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
    np.testing.assert_allclose(
        model.cholesky_ @ model.cholesky_.T, ref.covariance_, atol=1e-13
    )


def test_weight_metadata_routing():
    X = np.random.default_rng(3).normal(size=(40, 3))
    weights = np.linspace(0.1, 5, len(X))
    with config_context(enable_metadata_routing=True):
        mu = (
            EmpiricalMu()
            .set_fit_request(sample_weight=True)
            .set_partial_fit_request(sample_weight=True)
        )
        cov = (
            EmpiricalCovariance()
            .set_fit_request(sample_weight=True)
            .set_partial_fit_request(sample_weight=True)
        )
        prior = EmpiricalPrior(mu_estimator=mu, covariance_estimator=cov)
        prior.fit(X[:20], sample_weight=weights[:20])
        prior.partial_fit(X[20:], sample_weight=weights[20:])
    np.testing.assert_allclose(
        prior.return_distribution_.mu,
        np.average(X, axis=0, weights=weights),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        prior.return_distribution_.covariance,
        np.cov(X, rowvar=False, aweights=weights),
        atol=1e-13,
    )


@pytest.mark.parametrize(
    "estimator, attribute", [(EmpiricalMu, "mu_"), (EmpiricalCovariance, "covariance_")]
)
@pytest.mark.parametrize("chunk", [1, 2, 5])
@pytest.mark.parametrize("window", [None, 5])
def test_zero_weight_extremes_do_not_affect_centering(
    estimator, attribute, chunk, window
):
    X = np.array(
        [[1e308, -1e308], [-1e308, 1e308], [0.01, 0.02], [0.02, 0.04], [0.03, 0.01]]
    )
    weights = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    expected = estimator().fit(X[2:])
    options = {"store_cholesky": True} if estimator is EmpiricalCovariance else {}
    with np.errstate(over="raise", invalid="raise"):
        batch = estimator(window_size=window, **options).fit(X, sample_weight=weights)
        streamed = estimator(window_size=window, **options)
        for start in range(0, len(X), chunk):
            streamed.partial_fit(
                X[start : start + chunk], sample_weight=weights[start : start + chunk]
            )
    for result in (batch, streamed):
        np.testing.assert_allclose(
            getattr(result, attribute),
            getattr(expected, attribute),
            rtol=1e-13,
            atol=1e-16,
        )
        assert result.n_samples_seen_ == len(X)
        assert result.n_observations_ == len(X)


@pytest.mark.parametrize(
    "factory, attribute", [(EmpiricalMu, "mu_"), (EmpiricalCovariance, "covariance_")]
)
@pytest.mark.parametrize("window", [None, 7])
@pytest.mark.parametrize("factor", [1.0, 1e200])
def test_weighted_to_unweighted_row_and_block_updates(
    factory, attribute, window, factor
):
    X = np.random.default_rng(108).normal(size=(30, 3))
    weights = np.r_[np.full(10, factor), np.ones(20)]
    row_model = factory(window_size=window).fit(X[:10], sample_weight=weights[:10])
    block_model = factory(window_size=window).fit(X[:10], sample_weight=weights[:10])
    for i in range(10, len(X)):
        row_model.partial_fit(X[i : i + 1])
    block_model.partial_fit(X[10:])
    retained = X if window is None else X[-window:]
    w = weights if window is None else weights[-window:]
    expected = (
        np.average(retained, axis=0, weights=w)
        if factory is EmpiricalMu
        else np.cov(retained, rowvar=False, aweights=w / w.max())
    )
    for model in (row_model, block_model):
        np.testing.assert_allclose(getattr(model, attribute), expected, atol=1e-12)
