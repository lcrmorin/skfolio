"""Conditioned fallbacks and per-query residual guarantees without nearest repair."""

import pickle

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
        before = pickle.dumps(model)
        for infer in (
            lambda: model.solve(np.eye(5)),
            model._solve_snapshot,
            lambda: model.score(X[:2]),
        ):
            with pytest.raises(np.linalg.LinAlgError):
                infer()
        assert pickle.dumps(model) == before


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


@pytest.mark.parametrize("noise", [1e-6, 0.0])
def test_condition_limit_also_applies_to_fallback(noise):
    X = np.random.default_rng(25).normal(size=(50, 5))
    X[:, -1] = X[:, 0] + noise * X[:, -1]
    model = _RollingInverseCovariance(nearest=False)
    model.fit(X)
    with pytest.raises(np.linalg.LinAlgError):
        model.solve(np.eye(5))


def test_query_residual_limit_between_audits():
    rng = np.random.default_rng(25)
    X = rng.normal(size=(96, 8))
    X[24:72, -1] = X[24:72, 0] + np.geomspace(1e-1, 1e-8, 48) * X[24:72, -1]
    model = _RollingInverseCovariance(nearest=False, window_size=24)
    model.fit(X[:24])
    residual_rejections = 0
    accepted = 0
    for i in range(24, len(X)):
        model.partial_fit(X[i : i + 1])
        try:
            result = model.solve(np.eye(8))
        except np.linalg.LinAlgError as error:
            residual_rejections += "residual" in str(error)
            if model._precision is not None:
                with pytest.raises(np.linalg.LinAlgError, match="residual"):
                    model._solve_snapshot().solve(np.eye(8))
        else:
            accepted += 1
            residual = np.max(np.abs(model.covariance_ @ result - np.eye(8)), axis=0)
            assert np.all(residual <= 1e-9)
    assert residual_rejections > 0
    assert accepted > 40
    assert model.n_residual_checks_ > 1  # Full periodic audits remain enabled.


def test_few_probes_cannot_replace_full_inverse_audits():
    rng = np.random.default_rng(12)
    probes = rng.normal(size=(8, 3))
    direction = sla.null_space(probes.T)[:, 0]
    precision = np.eye(8) + 1e-3 * np.outer(direction, direction)
    np.testing.assert_allclose(precision @ probes, probes, rtol=0, atol=1e-14)
    assert np.linalg.norm(precision - np.eye(8), np.inf) > 1e-4
    # A condition proxy also cannot detect the wrong action in this direction.
    assert np.linalg.norm(precision, 1) < 1e8


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_checked_solves_handle_zero_tiny_and_large_rhs(snapshot, vector):
    X = np.random.default_rng(108).normal(size=(50, 5))
    model = _RollingInverseCovariance(nearest=False)
    model.fit(X)
    solve = model._solve_snapshot().solve if snapshot else model.solve
    for scale in [0.0, 1e-280, 1.0, 1e280]:
        rhs = np.arange(1, 6, dtype=float) * scale
        if not vector:
            rhs = np.column_stack([rhs, np.zeros(5)])
        actual = solve(rhs)
        assert np.isfinite(actual).all()
        if scale == 0:
            np.testing.assert_array_equal(actual, np.zeros_like(rhs))
        else:
            np.testing.assert_allclose(
                model.covariance_ @ (actual / scale), rhs / scale, rtol=1e-9, atol=1e-9
            )


def test_actual_rhs_check_cannot_be_hidden_by_larger_column():
    from skfolio.moments.covariance._rolling_inverse import _CovarianceSolveSnapshot

    precision = np.eye(3)
    precision[0, 0] += 1e-5
    snapshot = _CovarianceSolveSnapshot(precision, np.eye(3), _is_precision=True)
    rhs = np.array([[0, 1e-100], [1e100, 0], [0, 0]])
    # The first column is accurate and vastly larger; each RHS needs its own test.
    with pytest.raises(np.linalg.LinAlgError, match="residual"):
        snapshot.solve(rhs)


@pytest.mark.parametrize("precision", [False, True])
def test_corrupted_solver_is_rejected_without_state_mutation(precision):
    X = np.random.default_rng(110).normal(size=(50, 5))
    model = _RollingInverseCovariance(nearest=False)
    model.fit(X)
    if precision:
        assert model._precision is not None
        model._precision = model._precision * 1.01
    else:
        model._precision = None
        assert model.cholesky_ is not None
        model.cholesky_ = model.cholesky_ * 1.01
    before = pickle.dumps(model)
    for infer in (
        lambda: model.solve(np.eye(5)),
        lambda: model._solve_snapshot().solve(np.eye(5)),
        lambda: model.score(X[:2]),
    ):
        with pytest.raises(np.linalg.LinAlgError, match="residual"):
            infer()
    assert pickle.dumps(model) == before


def test_well_conditioned_fallback_reuses_its_condition_check(monkeypatch):
    import skfolio.moments.covariance._rolling_inverse as module

    X = np.random.default_rng(111).normal(size=(50, 5))
    model = _RollingInverseCovariance(nearest=False)
    with monkeypatch.context() as patch:
        # Reject the precision audit to exercise the independently safe factor.
        patch.setattr(
            module._RollingInverseCovariance, "_residual_ok", lambda *a: False
        )
        model.fit(X)
    assert model._precision is None
    assert model.factor_rcond_ >= 1 / model.max_condition
    assert model.cholesky_ is not None
    assert (
        condition_estimate(model.covariance_, model.cholesky_)
        >= 1 / model.max_condition
    )
    assert model.n_factor_condition_checks_ == 1
    expected = np.linalg.solve(model.covariance_, np.eye(5))

    def unexpected_check(*args):
        raise AssertionError("Should reuse the stored condition estimate")

    monkeypatch.setattr(module, "_factor_rcond", unexpected_check)
    for _ in range(3):
        np.testing.assert_allclose(
            model.solve(np.eye(5)), expected, rtol=1e-12, atol=1e-12
        )


def test_nonfinite_solve_is_rejected():
    from skfolio.moments.covariance._rolling_inverse import _CovarianceSolveSnapshot

    snapshot = _CovarianceSolveSnapshot(
        np.eye(3) * 10, np.eye(3) / 10, _is_precision=True
    )
    with pytest.raises(np.linalg.LinAlgError, match="residual"):
        snapshot.solve(np.ones(3) * 1e308)
