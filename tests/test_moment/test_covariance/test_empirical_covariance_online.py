"""Incremental empirical covariance: batch parity, state and numerical behavior."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from skfolio.exceptions import NonPositiveVarianceError
from skfolio.moments import EmpiricalCovariance


@pytest.mark.parametrize("window", [None, 7, 40])
@pytest.mark.parametrize("chunk_size", [1, 4, 17, 100])
@pytest.mark.parametrize("ddof", [0, 1, 3])
@pytest.mark.parametrize("centered", [False, True])
def test_partial_fit_matches_each_prefix(window, chunk_size, ddof, centered):
    X = np.random.default_rng(42).normal(size=(83, 4))
    model = EmpiricalCovariance(
        window_size=window, ddof=ddof, assume_centered=centered, nearest=False
    )
    minimum = max(ddof + 1, 1 if centered else 2)
    for start in range(0, len(X), chunk_size):
        stop = min(start + chunk_size, len(X))
        model.partial_fit(X[start:stop])
        retained = X[max(0, stop - window) if window else 0 : stop]
        assert model.n_samples_seen_ == stop
        assert model.n_observations_ == len(retained)
        location = np.zeros(4) if centered else retained.mean(axis=0)
        np.testing.assert_allclose(model.location_, location, atol=1e-14)
        if len(retained) < minimum:
            assert np.isnan(model.covariance_).all()
        else:
            deviations = retained - location
            expected = deviations.T @ deviations / (len(retained) - ddof)
            np.testing.assert_allclose(
                model.covariance_, expected, rtol=1e-12, atol=1e-14
            )


@pytest.mark.parametrize("window", [None, 11])
@pytest.mark.parametrize("centered", [False, True])
def test_fit_continue_reset_pickle_and_owned_buffer(window, centered):
    X = np.random.default_rng(5).normal(size=(60, 3))
    source = X[:20].copy()
    model = EmpiricalCovariance(window_size=window, assume_centered=centered).fit(
        source
    )
    source[:] = -999
    model = pickle.loads(pickle.dumps(model))
    model.partial_fit(X[20:40]).partial_fit(X[40:])
    ref = EmpiricalCovariance(window_size=window, assume_centered=centered).fit(X)
    np.testing.assert_allclose(model.covariance_, ref.covariance_, atol=1e-14)
    assert model.n_samples_seen_ == 60
    if window:
        np.testing.assert_array_equal(model._window.array(), X[-window:])
    else:
        assert model._window is None
    assert not hasattr(clone(model), "covariance_")
    model.fit(X[30:])
    assert model.n_samples_seen_ == 30
    ref.fit(X[30:])
    np.testing.assert_allclose(model.covariance_, ref.covariance_, atol=1e-14)


@pytest.mark.parametrize("higham", [False, True])
def test_positive_definite_repair_does_not_change_raw_state(higham):
    X = np.random.default_rng(7).normal(size=(30, 8))
    model = EmpiricalCovariance(higham=higham)
    with pytest.warns(UserWarning):
        model.partial_fit(X[:3])
    np.linalg.cholesky(model.covariance_)
    model.partial_fit(X[3:])
    ref = EmpiricalCovariance(higham=higham).fit(X)
    np.testing.assert_allclose(
        model.covariance_, ref.covariance_, rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("window", [None, 31])
def test_large_offset_long_stream(window):
    X = 1e9 + np.random.default_rng(6).normal(scale=0.01, size=(5000, 3))
    model = EmpiricalCovariance(window_size=window, nearest=False)
    for row in X:
        model.partial_fit(row[None, :])
    retained = X if window is None else X[-window:]
    shifted = retained - retained[0]
    expected = np.cov(shifted, rowvar=False)
    np.testing.assert_allclose(model.covariance_, expected, rtol=1e-11, atol=1e-15)


def test_invalid_update_does_not_consume_rows():
    X = np.random.default_rng(9).normal(size=(40, 2))
    model = EmpiricalCovariance(window_size=5).fit(X[:10])
    before = model.covariance_.copy()
    for invalid in [np.full((1, 2), np.nan), [[np.inf, 0]], [[0, 1, 2]]]:
        with pytest.raises(ValueError):
            model.partial_fit(invalid)
    with pytest.raises(NonPositiveVarianceError):
        model.partial_fit(np.ones((5, 2)))
    assert model.n_samples_seen_ == 10
    np.testing.assert_array_equal(model.covariance_, before)
    model.partial_fit(X[10:11])
    expected = EmpiricalCovariance(window_size=5).fit(X[:11])
    np.testing.assert_allclose(model.covariance_, expected.covariance_, atol=1e-14)


def test_feature_order_and_weighted_fit():
    X = pd.DataFrame(np.random.default_rng(3).normal(size=(10, 2)), columns=["a", "b"])
    model = EmpiricalCovariance().fit(X.iloc[:5])
    with pytest.raises(ValueError, match="order"):
        model.partial_fit(X.iloc[5:][["b", "a"]])
    model.fit(X, sample_weight=np.arange(1, 11))
    model.partial_fit(X)
    expected = EmpiricalCovariance().fit(
        np.concatenate([X, X]), sample_weight=np.r_[np.arange(1, 11), np.ones(10)]
    )
    np.testing.assert_allclose(model.covariance_, expected.covariance_, atol=1e-14)
    model.fit(X).partial_fit(X)
    assert model.n_samples_seen_ == 20


@pytest.mark.parametrize(
    "params", [{"window_size": 4}, {"ddof": 0}, {"assume_centered": True}]
)
def test_parameter_change_requires_reset(params):
    X = np.random.default_rng(1).normal(size=(10, 2))
    model = EmpiricalCovariance().fit(X)
    model.set_params(**params)
    with pytest.raises(ValueError, match="reset"):
        model.partial_fit(X)
    model.fit(X).partial_fit(X)


@pytest.mark.parametrize(
    "params",
    [
        {"window_size": 0},
        {"window_size": 1.5},
        {"window_size": True},
        {"window_size": 1},
        {"window_size": 3, "ddof": 3},
        {"ddof": -1},
        {"ddof": 0.5},
    ],
)
def test_invalid_configuration(params):
    with pytest.raises(ValueError):
        EmpiricalCovariance(**params).partial_fit([[1, 2]])


def test_one_asset_and_one_observation_uncentered():
    model = EmpiricalCovariance(window_size=1, assume_centered=True, ddof=0)
    model.partial_fit([[2]]).partial_fit([[3]])
    np.testing.assert_array_equal(model.covariance_, [[9]])
    np.testing.assert_array_equal(model.location_, [0])
    assert model.n_samples_seen_ == 2
