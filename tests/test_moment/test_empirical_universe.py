"""Appended columns preserve past moments and warm up without fabricated history."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import clone, config_context

from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.prior import EmpiricalPrior


@pytest.mark.parametrize("window", [None, 13])
@pytest.mark.parametrize("chunk", [1, 7, 40])
def test_append_assets_matches_fixed_schema(window, chunk):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("ABCD"))
    X.loc[:29, "C"] = np.nan
    X.loc[:49, "D"] = np.nan
    weights = rng.uniform(0.1, 3, len(X))
    mask = np.ones(X.shape, dtype=bool)
    mask[40:45, 1] = False
    for factory, attribute in [
        (EmpiricalMu, "mu_"),
        (EmpiricalCovariance, "covariance_"),
    ]:
        model = factory(window_size=window, allow_new_assets=True)
        fixed = factory(window_size=window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for lo, hi, width in [(0, 30, 2), (30, 50, 3), (50, 90, 4)]:
                for start in range(lo, hi, chunk):
                    stop = min(start + chunk, hi)
                    model.partial_fit(
                        X.iloc[start:stop, :width],
                        sample_weight=weights[start:stop],
                        active_mask=mask[start:stop, :width],
                    )
                    fixed.partial_fit(
                        X.iloc[start:stop],
                        sample_weight=weights[start:stop],
                        active_mask=mask[start:stop],
                    )
                    expected = getattr(fixed, attribute)
                    expected = (
                        expected[:width]
                        if expected.ndim == 1
                        else expected[:width, :width]
                    )
                    np.testing.assert_allclose(
                        getattr(model, attribute), expected, atol=1e-12
                    )
                    np.testing.assert_array_equal(
                        model.feature_names_in_, X.columns[:width]
                    )
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(
            getattr(restored, attribute), getattr(model, attribute)
        )
        assert clone(model).allow_new_assets


@pytest.mark.parametrize("factory", [EmpiricalMu, EmpiricalCovariance])
def test_rejected_new_schema_preserves_state(factory):
    X = pd.DataFrame(np.random.default_rng(10).normal(size=(20, 2)), columns=["A", "B"])
    model = factory(window_size=10, allow_new_assets=True).fit(X)
    before = pickle.dumps(model)
    for invalid in [
        X[["B", "A"]],
        X[["A"]],
        X.to_numpy(),
        X.assign(C=np.inf),
        X.rename(columns={"B": "A"}),
        X.rename(columns={"B": 1}),
    ]:
        with pytest.raises(ValueError):
            model.partial_fit(invalid)
        assert pickle.dumps(model) == before
    with pytest.raises(ValueError):
        model.partial_fit(X.assign(C=1.0), sample_weight=-np.ones(len(X)))
    assert pickle.dumps(model) == before
    model.fit(X.rename(columns={"A": "Z"}))
    assert model.feature_names_in_[0] == "Z"


@pytest.mark.parametrize("factory", [EmpiricalMu, EmpiricalCovariance])
def test_new_assets_opt_in_and_warmup(factory):
    X = pd.DataFrame(np.random.default_rng(10).normal(size=(20, 2)), columns=["A", "B"])
    with pytest.raises(ValueError):
        factory().fit(X).partial_fit(X.assign(C=1.0))
    with pytest.raises(ValueError, match="DataFrame"):
        factory(allow_new_assets=True).fit(X.to_numpy())
    model = factory(allow_new_assets=True).fit(X)
    new = X.iloc[:1].assign(C=0.2)
    model.partial_fit(new)
    assert model.n_features_in_ == 3
    if factory is EmpiricalMu:
        assert model.mu_[2] == 0.2
    else:
        assert np.isnan(model.covariance_[2]).all()
        model.partial_fit(new.assign(C=0.4))
        assert np.isfinite(model.covariance_).all()


@pytest.mark.parametrize("log_normal", [False, True])
@pytest.mark.parametrize("history", [None, 12])
def test_prior_append_history_and_snapshot(log_normal, history):
    X = pd.DataFrame(
        np.random.default_rng(9).normal(0, 0.01, (40, 3)), columns=list("ABC")
    )
    model = EmpiricalPrior(
        allow_new_assets=True,
        max_history=history,
        is_log_normal=log_normal,
        investment_horizon=1 if log_normal else None,
    ).fit(X.iloc[:20, :2])
    old = model.return_distribution_
    old_returns = old.returns.copy()
    model.partial_fit(X.iloc[20:21])
    assert np.isnan(model.return_distribution_.covariance[2]).all()
    assert np.isnan(model._returns_buffer.array[:-1, 2]).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.partial_fit(X.iloc[21:])
    reference_data = X.copy()
    reference_data.iloc[:20, 2] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reference = EmpiricalPrior(
            is_log_normal=log_normal,
            investment_horizon=1 if log_normal else None,
            max_history=history,
        ).fit(reference_data)
    for name in ("mu", "covariance", "returns"):
        np.testing.assert_allclose(
            getattr(model.return_distribution_, name),
            getattr(reference.return_distribution_, name),
            atol=1e-12,
        )
    np.testing.assert_array_equal(old.returns, old_returns)
    assert old.covariance.shape == (2, 2)
    model.fit(X.iloc[:20, :1])
    assert model.n_features_in_ == 1


def test_prior_rejects_incompatible_estimators_and_bad_schema():
    X = pd.DataFrame(np.random.default_rng(9).normal(size=(20, 2)), columns=list("AB"))
    with pytest.raises(ValueError, match="Explicit moment estimators"):
        EmpiricalPrior(mu_estimator=EmpiricalMu(), allow_new_assets=True).fit(X)
    with config_context(enable_metadata_routing=True):
        model = EmpiricalPrior(
            allow_new_assets=True,
            mu_estimator=EmpiricalMu(allow_new_assets=True).set_partial_fit_request(
                active_mask=True
            ),
            covariance_estimator=EmpiricalCovariance(
                allow_new_assets=True
            ).set_partial_fit_request(active_mask=True),
        ).fit(X)
        before = pickle.dumps(model)
        with pytest.raises(ValueError, match="original order"):
            model.partial_fit(X[["B", "A"]])
        assert pickle.dumps(model) == before
        model.partial_fit(
            X.assign(C=X.A * 0.3), active_mask=np.ones((20, 3), dtype=bool)
        )
    assert model.n_features_in_ == 3
