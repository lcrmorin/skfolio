"""Integration of incremental empirical moments through the existing prior."""

import numpy as np
import pytest
from sklearn import config_context

from skfolio.model_selection import online_score
from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.prior import EmpiricalPrior


@pytest.mark.parametrize("window", [None, 12])
@pytest.mark.parametrize("chunk_size", [1, 7, 40])
@pytest.mark.parametrize("log_normal", [False, True])
@pytest.mark.parametrize("routing", [False, True])
def test_streamed_prior_matches_batch(window, chunk_size, log_normal, routing):
    X = np.random.default_rng(42).normal(scale=0.01, size=(65, 3))
    params = dict(
        mu_estimator=EmpiricalMu(window_size=window),
        covariance_estimator=EmpiricalCovariance(window_size=window),
        max_history=window,
        is_log_normal=log_normal,
        investment_horizon=21 if log_normal else None,
    )
    with config_context(enable_metadata_routing=routing):
        model = EmpiricalPrior(**params).fit(X[:10])
        for start in range(10, len(X), chunk_size):
            stop = min(start + chunk_size, len(X))
            model.partial_fit(X[start:stop])
            reference = EmpiricalPrior(**params).fit(X[:stop]).return_distribution_
            result = model.return_distribution_
            np.testing.assert_allclose(result.mu, reference.mu, atol=1e-14)
            np.testing.assert_allclose(
                result.covariance, reference.covariance, atol=1e-14
            )
            np.testing.assert_array_equal(result.returns, reference.returns)
        model.fit(X[-10:])
        assert model.mu_estimator_.n_samples_seen_ == 10
        assert model.covariance_estimator_.n_samples_seen_ == 10
        np.testing.assert_array_equal(model.return_distribution_.returns, X[-10:])


def test_default_prior_warmup_and_history_independent_of_moments():
    X = np.random.default_rng(4).normal(size=(20, 3))
    model = EmpiricalPrior(max_history=4).partial_fit(X[:1])
    assert np.isnan(model.return_distribution_.covariance).all()
    model.partial_fit(X[1:])
    reference = EmpiricalPrior().fit(X).return_distribution_
    np.testing.assert_allclose(model.return_distribution_.mu, reference.mu, atol=1e-14)
    np.testing.assert_allclose(
        model.return_distribution_.covariance, reference.covariance, atol=1e-14
    )
    np.testing.assert_array_equal(model.return_distribution_.returns, X[-4:])


@pytest.mark.parametrize("window", [None, 20])
def test_online_scores_match_causal_batch_refits(window):
    X = np.random.default_rng(14).normal(size=(80, 3))
    model = EmpiricalCovariance(window_size=window)
    scores = online_score(model, X, warmup_size=30, test_size=10, per_step=True)
    expected = [
        EmpiricalCovariance(window_size=window)
        .fit(X[:start])
        .score(X[start : start + 10])
        for start in range(30, 80, 10)
    ]
    np.testing.assert_allclose(scores, expected, rtol=1e-12, atol=1e-12)
    assert not hasattr(model, "covariance_")
