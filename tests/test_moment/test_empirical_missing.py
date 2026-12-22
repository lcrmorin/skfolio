"""Independent pairwise references for missing observations and structural exits."""

import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.utils import get_tags

from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.prior import EmpiricalPrior


def reference(X, weights, active, window, ddof=1, assume_centered=False):
    start = max(0, len(X) - window) if window else 0
    data = X[start:].copy()
    w = weights[start:]
    for j in range(X.shape[1]):
        exits = np.flatnonzero(~active[:, j])
        last_exit = exits[-1] if len(exits) else -1
        data[np.arange(start, len(X)) <= last_exit, j] = np.nan
    mu = np.full(X.shape[1], np.nan)
    cov = np.full((X.shape[1], X.shape[1]), np.nan)
    for i in range(X.shape[1]):
        valid = np.isfinite(data[:, i]) & (w > 0)
        if valid.any():
            mu[i] = (
                0 if assume_centered else np.average(data[valid, i], weights=w[valid])
            )
        for j in range(X.shape[1]):
            valid = np.isfinite(data[:, i]) & np.isfinite(data[:, j]) & (w > 0)
            if valid.sum() < max(ddof + 1, 1 if assume_centered else 2):
                continue
            pair = data[valid][:, [i, j]]
            weight = w[valid] / np.max(w[valid])
            centered = (
                pair
                if assume_centered
                else pair - np.average(pair, weights=weight, axis=0)
            )
            cov[i, j] = np.sum(weight * centered[:, 0] * centered[:, 1]) / (
                weight.sum() - ddof * (weight @ weight) / weight.sum()
            )
    return mu, cov


@pytest.mark.parametrize("window", [None, 17])
@pytest.mark.parametrize("chunk", [1, 7, 40])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("centered", [False, True])
def test_missing_weighted_pairwise_reference(window, chunk, weighted, centered):
    rng = np.random.default_rng(16)
    X = rng.normal(size=(100, 4))
    X[35::5, 1] = np.nan
    X[38::7, 2] = np.nan
    weights = rng.uniform(0.3, 2, len(X)) if weighted else np.ones(len(X))
    active = np.ones(X.shape, dtype=bool)
    # Start dense, then switch without discarding the initial history.
    mu = EmpiricalMu(window_size=window).fit(X[:30], sample_weight=weights[:30])
    cov = EmpiricalCovariance(
        window_size=window, nearest=False, assume_centered=centered, store_cholesky=True
    ).fit(X[:30], sample_weight=weights[:30])
    for start in range(30, len(X), chunk):
        stop = min(start + chunk, len(X))
        mu.partial_fit(X[start:stop], sample_weight=weights[start:stop])
        cov.partial_fit(X[start:stop], sample_weight=weights[start:stop])
        expected_mu, expected_cov = reference(
            X[:stop], weights[:stop], active[:stop], window, assume_centered=centered
        )
        plain_mu, _ = reference(X[:stop], weights[:stop], active[:stop], window)
        np.testing.assert_allclose(mu.mu_, plain_mu, atol=1e-12)
        np.testing.assert_allclose(cov.location_, expected_mu, atol=1e-12)
        np.testing.assert_allclose(cov.covariance_, expected_cov, atol=1e-12)
        if cov.cholesky_ is not None:
            np.testing.assert_allclose(
                cov.cholesky_ @ cov.cholesky_.T, expected_cov, atol=1e-12
            )


@pytest.mark.parametrize("window", [None, 13])
@pytest.mark.parametrize("chunk", [1, 9, 60])
def test_exits_return_and_warmup(window, chunk):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(70, 3))
    active = np.ones(X.shape, dtype=bool)
    active[:8, 2] = False
    active[28:36, 1] = False
    active[50:, 2] = False
    weights = rng.uniform(0.5, 2.0, len(X))
    mu = EmpiricalMu(window_size=window)
    cov = EmpiricalCovariance(window_size=window, nearest=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for start in range(0, len(X), chunk):
            stop = min(start + chunk, len(X))
            mu.partial_fit(
                X[start:stop],
                sample_weight=weights[start:stop],
                active_mask=active[start:stop],
            )
            cov.partial_fit(
                X[start:stop],
                sample_weight=weights[start:stop],
                active_mask=active[start:stop],
            )
            expected_mu, expected_cov = reference(
                X[:stop], weights[:stop], active[:stop], window
            )
            # Apply the existing finite-active-block contract, independently of moment accumulation.
            reference_estimator = EmpiricalCovariance(nearest=False)
            reference_estimator._set_covariance(expected_cov)
            np.testing.assert_allclose(mu.mu_, expected_mu, atol=1e-12)
            np.testing.assert_allclose(
                cov.covariance_, reference_estimator.covariance_, atol=1e-12
            )


def test_missing_prior_routing_and_nonfinite_rejection():
    X = np.random.default_rng(8).normal(size=(30, 3))
    mask = np.ones(X.shape, dtype=bool)
    mask[:10, 2] = False
    X[15, 1] = np.nan
    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mu = (
            EmpiricalMu()
            .set_fit_request(active_mask=True)
            .set_partial_fit_request(active_mask=True)
        )
        cov = (
            EmpiricalCovariance()
            .set_fit_request(active_mask=True)
            .set_partial_fit_request(active_mask=True)
        )
        model = EmpiricalPrior(
            mu_estimator=mu, covariance_estimator=cov, max_history=10
        ).fit(X[:20], active_mask=mask[:20])
        model.partial_fit(X[20:], active_mask=mask[20:])
    assert np.isfinite(model.return_distribution_.covariance).all()
    assert np.isfinite(model.return_distribution_.returns).all()
    before = model.covariance_estimator_.covariance_.copy()
    with pytest.raises(ValueError):
        model.covariance_estimator_.partial_fit([[np.inf, 0, 0]])
    np.testing.assert_array_equal(model.covariance_estimator_.covariance_, before)


@pytest.mark.parametrize("estimator", [EmpiricalMu, EmpiricalCovariance])
def test_missing_window_recovers_after_dominant_and_zero_weights(estimator):
    X = np.random.default_rng(108).normal(size=(20, 3))
    X[1, 1] = np.nan
    weights = np.r_[1e100, np.ones(8), np.zeros(5), np.ones(6)]
    model = estimator(window_size=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i in range(len(X)):
            model.partial_fit(X[i : i + 1], sample_weight=weights[i : i + 1])
            if i == 13:
                output = (
                    model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
                )
                assert np.isnan(output).all()
    mu, cov = reference(X, weights, np.ones(X.shape, dtype=bool), window=5)
    output = model.mu_ if isinstance(model, EmpiricalMu) else model.covariance_
    np.testing.assert_allclose(
        output, mu if isinstance(model, EmpiricalMu) else cov, atol=1e-12
    )


@pytest.mark.parametrize("estimator", [EmpiricalMu, EmpiricalCovariance])
def test_missing_data_support_is_advertised(estimator):
    assert get_tags(estimator()).input_tags.allow_nan


@pytest.mark.parametrize("estimator", [EmpiricalMu, EmpiricalCovariance])
@pytest.mark.parametrize("missing", [False, True])
def test_batch_rejects_zero_weight_window_consistently(estimator, missing):
    X = np.random.default_rng(108).normal(size=(10, 3))
    if missing:
        X[6, 1] = np.nan
    with pytest.raises(ValueError, match="positive weight"):
        estimator(window_size=5).fit(X, sample_weight=np.r_[np.ones(5), np.zeros(5)])


@pytest.mark.parametrize("mask", [None, "all", "exit"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(
    "ddof, weights, message",
    [(3, None, "ddof"), (1, [1, 0, 0], "effective observations")],
)
def test_invalid_batch_weights_and_ddof_rejected_before_mask_dispatch(
    mask, missing, ddof, weights, message
):
    X = np.array([[0.01, 0.02], [0.02, 0.04], [0.03, 0.01]])
    if missing:
        X[0, 1] = np.nan
    active = None if mask is None else np.ones_like(X, dtype=bool)
    if mask == "exit":
        active[0, 1] = False
    with pytest.raises(ValueError, match=message):
        EmpiricalCovariance(ddof=ddof).fit(X, sample_weight=weights, active_mask=active)


@pytest.mark.parametrize(
    "factory, attribute", [(EmpiricalMu, "mu_"), (EmpiricalCovariance, "covariance_")]
)
def test_all_true_mask_preserves_dense_fit_and_update(factory, attribute):
    X = np.random.default_rng(42).normal(size=(30, 3))
    model = factory(window_size=10).fit(
        X[:15], active_mask=np.ones((15, 3), dtype=bool)
    )
    model.partial_fit(X[15:], active_mask=np.ones((15, 3), dtype=bool))
    expected = factory(window_size=10).fit(X)
    np.testing.assert_allclose(
        getattr(model, attribute), getattr(expected, attribute), atol=1e-14
    )
    assert model._masked_summary is None


def test_batch_keeps_genuine_asset_warmup():
    X = np.array([[0.01, np.nan], [0.02, np.nan], [0.03, 0.04]])
    model = EmpiricalCovariance().fit(X, sample_weight=[1, 1, 1])
    np.testing.assert_allclose(model.covariance_[0, 0], 1e-4)
    assert np.isnan(model.covariance_[1]).all()
