"""Incremental empirical means agree with fresh fits on the retained observations."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from skfolio.moments import EmpiricalMu


@pytest.mark.parametrize("window", [None, 1, 7, 40])
@pytest.mark.parametrize("block_size", [1, 4, 17, 100])
def test_partial_fit_matches_each_prefix(window, block_size):
    X = np.random.default_rng(42).normal(size=(83, 4))
    model = EmpiricalMu(window_size=window)
    for start in range(0, len(X), block_size):
        end = min(start + block_size, len(X))
        model.partial_fit(X[start:end])
        expected = X[max(0, end - window) : end] if window else X[:end]
        np.testing.assert_allclose(model.mu_, expected.mean(axis=0), atol=1e-14)
        assert model.n_samples_seen_ == end
        assert model.n_observations_ == len(expected)


def test_fit_resets_and_partial_fit_continues():
    X = np.random.default_rng(2).normal(size=(30, 3))
    model = EmpiricalMu(window_size=9).fit(X[:12])
    model.partial_fit(X[12:15])
    np.testing.assert_allclose(model.mu_, X[6:15].mean(axis=0))
    model.fit(X[20:])
    assert model.n_samples_seen_ == 10
    np.testing.assert_allclose(model.mu_, X[-9:].mean(axis=0))
    model.set_params(window_size=None).fit(X[:4]).partial_fit(X[4:])
    np.testing.assert_allclose(model.mu_, X.mean(axis=0))


def test_buffer_owns_data_and_stays_bounded():
    X = np.random.default_rng(3).normal(size=(100, 2))
    first = X[:10].copy()
    model = EmpiricalMu(window_size=8).fit(first)
    first[:] = 1e6
    for row in X[10:]:
        model.partial_fit(row[None, :])
    np.testing.assert_allclose(model.mu_, X[-8:].mean(axis=0))
    assert model._window.values.shape == (8, 2)
    assert EmpiricalMu().fit(X)._window is None


def test_pickle_clone_and_feature_names():
    X = pd.DataFrame(np.random.default_rng(4).normal(size=(20, 3)), columns=list("abc"))
    model = EmpiricalMu(window_size=7).fit(X[:9])
    restored = pickle.loads(pickle.dumps(model)).partial_fit(X[9:])
    np.testing.assert_allclose(restored.mu_, X[-7:].mean())
    np.testing.assert_array_equal(restored.feature_names_in_, X.columns)
    assert not hasattr(clone(model), "mu_")
    with pytest.raises(ValueError, match="order"):
        model.partial_fit(X.loc[:, ["b", "a", "c"]])
    np.testing.assert_allclose(model.mu_, X[2:9].mean())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_update_leaves_mean_unchanged(bad):
    model = EmpiricalMu(window_size=3).fit([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        model.partial_fit([[bad, 5]])
    np.testing.assert_array_equal(model.mu_, [2, 3])
    assert model.n_samples_seen_ == 2
    model.partial_fit([[5, 6]])
    np.testing.assert_allclose(model.mu_, [3, 4])


def test_changing_window_requires_reset():
    model = EmpiricalMu(window_size=3).fit([[1, 2], [3, 4]])
    model.set_params(window_size=5)
    with pytest.raises(ValueError, match="reset"):
        model.partial_fit([[5, 6]])
    model.fit([[5, 6]])
    np.testing.assert_array_equal(model.mu_, [5, 6])


def test_large_offset_long_stream():
    X = 1e9 + np.random.default_rng(5).normal(scale=0.01, size=(5000, 3))
    model = EmpiricalMu(window_size=31)
    for row in X:
        model.partial_fit(row[None, :])
    expected = X[-31:][0] + (X[-31:] - X[-31:][0]).mean(axis=0)
    np.testing.assert_allclose(model.mu_, expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        EmpiricalMu(window_size=window).partial_fit([[1, 2]])
