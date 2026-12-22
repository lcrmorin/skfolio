"""Stability requirements for the private rolling-inverse experiment."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from skfolio.moments import EmpiricalCovariance
from skfolio.moments.covariance._rolling_inverse import (
    _RollingInverseCovariance,
    _precision_modify,
)


def assert_inference(model, reference, rhs, heldout):
    """Check independent solve, backward error and Gaussian likelihood references."""
    expected = np.linalg.solve(reference, rhs)
    actual = model.solve(rhs)
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-10)
    residual = np.linalg.norm(reference @ actual - rhs)
    scale = np.linalg.norm(reference) * np.linalg.norm(actual) + np.linalg.norm(rhs)
    assert residual / scale < 1e-11
    centered = heldout - model.location_
    distances = np.sum(centered * np.linalg.solve(reference, centered.T).T, axis=1)
    expected_score = -0.5 * (
        np.linalg.slogdet(reference)[1]
        + distances.mean()
        + len(reference) * np.log(2 * np.pi)
    )
    np.testing.assert_allclose(
        model.score(heldout), expected_score, rtol=2e-9, atol=1e-9
    )


@pytest.mark.parametrize("subtract", [False, True])
def test_inverse_rank_update_and_logdet(subtract):
    rng = np.random.default_rng(105)
    A = rng.normal(size=(8, 8))
    A = A @ A.T + np.eye(8)
    v = rng.normal(scale=0.1, size=8)
    P = np.linalg.inv(A)
    before = P.copy()
    result, logdet = _precision_modify(P, np.linalg.slogdet(A)[1], v, subtract=subtract)
    changed = A + (-1 if subtract else 1) * np.outer(v, v)
    np.testing.assert_allclose(result, np.linalg.inv(changed), atol=1e-13)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(changed)[1], atol=1e-13)
    np.testing.assert_array_equal(P, before)


def test_singular_downdate_is_rejected():
    with pytest.raises(np.linalg.LinAlgError, match="Unsafe"):
        _precision_modify(np.eye(3), 0.0, np.array([1.0, 0, 0]), subtract=True)


@pytest.mark.parametrize("window", [None, 31])
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("block", [1, 7, 40])
def test_weighted_stream_matches_independent_batch(window, centered, block):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(190, 5))
    weights = rng.uniform(0.3, 3.0, len(X))
    weights[::9] = 0
    model = _RollingInverseCovariance(
        window_size=window, assume_centered=centered, nearest=False
    ).fit(X[:40], sample_weight=weights[:40])
    rhs = rng.normal(size=(5, 3))
    heldout = rng.normal(size=(4, 5))
    for start in range(40, len(X), block):
        stop = min(start + block, len(X))
        model.partial_fit(X[start:stop], sample_weight=weights[start:stop])
        first = 0 if window is None else max(0, stop - window)
        data, w = X[first:stop], weights[first:stop]
        if centered:
            reference = (data.T * w) @ data / (w.sum() - (w @ w) / w.sum())
        else:
            reference = np.cov(data, rowvar=False, aweights=w)
        assert_inference(model, reference, rhs, heldout)
    assert model.n_precision_rebuilds_ > 1
    assert model.n_residual_checks_ > 1
    if window is None or block < window:
        assert model.n_precision_updates_ > 0


@pytest.mark.parametrize("centered", [False, True])
def test_long_stream_scale_changes_and_rebuilds(centered):
    rng = np.random.default_rng(24)
    X = rng.normal(size=(1100, 4))
    weights = np.r_[np.ones(300) * 1e-150, np.ones(400) * 1e150, np.ones(400)]
    model = _RollingInverseCovariance(
        window_size=63,
        assume_centered=centered,
        nearest=False,
        refresh_interval=32,
        check_interval=8,
    ).fit(X[:80], sample_weight=weights[:80])
    for i in range(80, len(X)):
        model.partial_fit(X[i : i + 1], sample_weight=weights[i : i + 1])
        if i % 19 == 0 or i in (300, 363, 700, 763, 1099):
            data, w = X[i - 62 : i + 1], weights[i - 62 : i + 1]
            w = w / w.max()
            location = np.zeros(4) if centered else np.average(data, axis=0, weights=w)
            delta = data - location
            denominator = w.sum() - (w @ w) / w.sum()
            if denominator <= len(w) * np.finfo(float).eps * w.sum():
                assert np.isnan(model.covariance_).all()
                continue
            reference = (delta.T * w) @ delta / denominator
            if np.linalg.cond(reference) > model.max_condition:
                assert model._precision is None
                with pytest.raises(np.linalg.LinAlgError):
                    model.solve(np.eye(4))
                continue
            assert_inference(model, reference, np.eye(4), X[:3])
    assert model.n_precision_rebuilds_ > 20


def test_ill_conditioned_repaired_and_singular_fallbacks():
    rng = np.random.default_rng(25)
    X = rng.normal(size=(50, 5))
    X[:, -1] = X[:, 0] + 1e-5 * X[:, -1]
    model = _RollingInverseCovariance(nearest=False, max_condition=1e6).fit(X)
    assert model._precision is None
    assert model.cholesky_ is not None
    with pytest.raises(np.linalg.LinAlgError, match="max_condition"):
        model.solve(np.ones(5))
    X[:, -1] = X[:, 0]
    model.fit(X)
    assert model._precision is None
    with pytest.raises(np.linalg.LinAlgError):
        model.solve(np.ones(5))
    with pytest.warns(UserWarning):
        repaired = _RollingInverseCovariance().fit(X)
    assert repaired._precision is None
    assert repaired.n_precision_fallbacks_ == 1
    # Positive-definite repair alone is not a condition-number guarantee.
    with pytest.raises(np.linalg.LinAlgError, match="max_condition"):
        repaired.solve(np.ones(5))


def test_periodic_audit_recovers_corrupted_candidate():
    X = np.random.default_rng(26).normal(size=(80, 5))
    model = _RollingInverseCovariance(window_size=40, check_interval=1).fit(X[:40])
    model._raw_inverse = model._raw_inverse * 1.01
    model.partial_fit(X[40:41])
    assert model._last_inverse_action == "rebuild"
    reference = np.cov(X[1:41], rowvar=False)
    assert_inference(model, reference, np.eye(5), X[:3])


def test_rejected_downdate_rebuilds(monkeypatch):
    X = np.random.default_rng(27).normal(size=(80, 5))
    model = _RollingInverseCovariance(window_size=40).fit(X[:40])

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("forced cancellation")

    monkeypatch.setattr(
        "skfolio.moments.covariance._rolling_inverse._precision_modify", fail
    )
    model.partial_fit(X[40:41])
    assert model._last_inverse_action == "rebuild"
    assert_inference(model, np.cov(X[1:41], rowvar=False), np.eye(5), X[:3])


def test_warmup_missing_universe_and_stale_covariance():
    rng = np.random.default_rng(28)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("ABCD"))
    model = _RollingInverseCovariance(
        window_size=40, allow_new_assets=True
    ).partial_fit(X.iloc[:1, :3])
    assert model._precision is None
    with pytest.raises(ValueError, match="finite"):
        model.solve(np.ones(3))
    model.partial_fit(X.iloc[1:40, :3])
    model.partial_fit(X.iloc[40:41])
    assert model._precision is None  # new asset is still warming up
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.partial_fit(X.iloc[41:50])
    assert model._raw_inverse is None  # pairwise statistics require rebuilding
    model.partial_fit(X.iloc[50:51].assign(B=np.nan))
    reference = model.covariance_.copy()
    assert_inference(model, reference, np.eye(4), X.iloc[:3].to_numpy())
    model.covariance_ *= 2
    np.testing.assert_allclose(
        model.solve(np.eye(4)), np.linalg.inv(reference * 2), atol=1e-12
    )
    heldout = X.iloc[:3].copy()
    heldout.iloc[0, 1] = np.nan
    assert np.isfinite(model.score(heldout))
    model.fit(X)
    assert model.n_precision_rebuilds_ == 1
    assert clone(model).refresh_interval == model.refresh_interval
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.solve(np.eye(4)), model.solve(np.eye(4)))


def test_invalid_update_preserves_precision_and_history():
    X = np.random.default_rng(29).normal(size=(40, 4))
    model = _RollingInverseCovariance(window_size=30).fit(X)
    before = pickle.dumps(model)
    with pytest.raises(ValueError):
        model.partial_fit([[np.inf, 0, 0, 0]])
    assert pickle.dumps(model) == before
    for rhs in ([1, 2], np.ones((4, 2, 1)), [np.nan] * 4):
        with pytest.raises(ValueError):
            model.solve(rhs)


@pytest.mark.parametrize(
    "params",
    [{"refresh_interval": 0}, {"check_interval": True}, {"max_condition": np.inf}],
)
def test_invalid_controls(params):
    with pytest.raises(ValueError):
        _RollingInverseCovariance(**params).fit(
            np.random.default_rng(0).normal(size=(20, 3))
        )


def test_active_exits_and_reentry_force_rebuilds():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 4))
    inverse = _RollingInverseCovariance(window_size=30).fit(X[:30])
    reference = EmpiricalCovariance(window_size=30).fit(X[:30])
    for start, stop, active in [(30, 40, False), (40, 60, True), (60, 90, True)]:
        mask = np.ones((stop - start, 4), dtype=bool)
        mask[:, 2] = active
        inverse.partial_fit(X[start:stop], active_mask=mask)
        reference.partial_fit(X[start:stop], active_mask=mask)
        np.testing.assert_allclose(
            inverse.covariance_, reference.covariance_, atol=1e-13
        )
        assert inverse._raw_inverse is None
        assert inverse._last_inverse_action != "rank_update"
        if active:
            assert_inference(inverse, reference.covariance_, np.eye(4), X[:3])


def test_rolling_rank_loss_falls_back_then_recovers():
    rng = np.random.default_rng(51)
    X = rng.normal(size=(45, 4))
    X[8:16, -1] = X[8:16, 0]
    model = _RollingInverseCovariance(window_size=8).fit(X[:8])
    observed_fallback = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i in range(8, len(X)):
            model.partial_fit(X[i : i + 1])
            if i == 15:
                observed_fallback = model._precision is None
                with pytest.raises(np.linalg.LinAlgError):
                    model.solve(np.eye(4))
            if np.linalg.cond(model.covariance_) < 1e5:
                assert_inference(
                    model, np.cov(X[i - 7 : i + 1], rowvar=False), np.eye(4), X[:2]
                )
    assert observed_fallback
    assert model.n_precision_fallbacks_ > 0
    assert model._precision is not None


@pytest.mark.parametrize("fallback", [False, True])
def test_solve_snapshot_owns_fixed_system_and_validates_queries(fallback):
    rng = np.random.default_rng(92)
    X = rng.normal(size=(90, 5))
    model = _RollingInverseCovariance(window_size=40).fit(X[:40])
    if fallback:
        # Exercise the safe Cholesky branch without lowering the allowed condition
        # number below that of this well-conditioned matrix.
        model._precision = None
    covariance = model.covariance_.copy()
    snapshot = model._solve_snapshot()
    assert snapshot._is_precision is not fallback
    assert not snapshot._matrix.flags.writeable
    stored = model.cholesky_ if fallback else model._precision
    assert not np.shares_memory(snapshot._matrix, stored)
    assert not np.shares_memory(snapshot._covariance, model.covariance_)
    assert not snapshot._covariance.flags.writeable

    # Both direct mutation and ordinary updates leave the old solve problem fixed.
    model.covariance_ *= 2
    fresh = model._solve_snapshot()
    np.testing.assert_allclose(fresh.solve(np.eye(5)), np.linalg.inv(2 * covariance))
    model.partial_fit(X[40:])
    rhs = rng.normal(size=(5, 2))
    for _ in range(12):
        expected = np.linalg.solve(covariance, rhs)
        result = snapshot.solve(rhs)
        np.testing.assert_allclose(result, expected, rtol=2e-12, atol=1e-12)
        # A later query depends on the earlier solve, so these cannot be batched.
        rhs = 0.1 * result / np.linalg.norm(result) + 1
    np.testing.assert_allclose(
        snapshot.solve(np.ones(5)), np.linalg.solve(covariance, np.ones(5))
    )
    for invalid in (np.ones(4), np.ones((5, 1, 1)), [np.inf] * 5, [np.nan] * 5):
        with pytest.raises(ValueError):
            snapshot.solve(invalid)


def test_solve_snapshot_rejects_warmup_and_matches_repair_fallback():
    from sklearn.exceptions import NotFittedError

    model = _RollingInverseCovariance()
    with pytest.raises(NotFittedError):
        model._solve_snapshot()
    X = np.random.default_rng(93).normal(size=(40, 4))
    model.partial_fit(X[:1])
    with pytest.raises(ValueError, match="finite"):
        model._solve_snapshot()
    X[:, -1] = X[:, 0]
    with pytest.warns(UserWarning):
        model.fit(X)
    with pytest.raises(np.linalg.LinAlgError, match="max_condition"):
        model._solve_snapshot()
    model.fit(np.random.default_rng(94).normal(size=(40, 4)))
    model._precision = None
    snapshot = model._solve_snapshot()
    assert not snapshot._is_precision
    np.testing.assert_allclose(snapshot.solve(np.eye(4)), model.solve(np.eye(4)))
    model.cholesky_ = np.full((4, 4), np.nan)
    with pytest.raises(ValueError):
        model._solve_snapshot()
