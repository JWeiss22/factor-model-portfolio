import numpy as np
import pandas as pd
import pytest

from src.backtest import max_drawdown, month_end_positions, run_backtest
from src.covariance import factor_covariance, ledoit_wolf_covariance, sample_covariance
from src.portfolio import equal_weights, min_variance_weights, min_variance_weights_long_only


def factor_returns(n_days: int = 1500, n_assets: int = 15, seed: int = 0) -> np.ndarray:
    """Synthetic returns from a 2-factor model plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, 2))
    B = rng.uniform(0.2, 1.5, (n_assets, 2))
    noise = rng.normal(0, 1, (n_days, n_assets)) * rng.uniform(0.005, 0.02, n_assets)
    return f @ B.T + noise


def as_frame(R: np.ndarray) -> pd.DataFrame:
    dates = pd.bdate_range("2015-01-01", periods=len(R))
    return pd.DataFrame(R, index=dates, columns=[f"S{i}" for i in range(R.shape[1])])


# ---------------------------------------------------------------- covariance
@pytest.mark.parametrize("k", [1, 3, 5])
def test_factor_covariance_is_positive_definite(k):
    fc = factor_covariance(factor_returns(), k)
    S = fc.matrix
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() > 0
    assert np.all(fc.D > 0)


def test_factor_covariance_matches_sample_diagonal():
    # B F B^T + D reproduces each stock's sample variance exactly (D absorbs the rest)
    R = factor_returns()
    assert np.allclose(np.diag(factor_covariance(R, 3).matrix), np.diag(sample_covariance(R)))


def test_factor_covariance_positive_definite_when_T_less_than_N():
    # Sample covariance is singular when there are fewer days than stocks; the factor model is not
    R = factor_returns(n_days=20, n_assets=40)
    assert np.linalg.matrix_rank(sample_covariance(R)) < 40
    assert np.linalg.eigvalsh(factor_covariance(R, 3).matrix).min() > 0


def test_ledoit_wolf_matches_scikit_learn():
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    R = factor_returns(n_days=300, n_assets=30)
    ours, delta = ledoit_wolf_covariance(R)
    ref, ref_delta = sklearn_cov.ledoit_wolf(R)
    assert np.allclose(ours, ref)
    assert np.isclose(delta, ref_delta)


def test_ledoit_wolf_is_positive_definite_and_shrinks_more_with_less_data():
    _, delta_long = ledoit_wolf_covariance(factor_returns(n_days=2000, n_assets=40))
    short, delta_short = ledoit_wolf_covariance(factor_returns(n_days=30, n_assets=40))
    assert np.linalg.eigvalsh(short).min() > 0          # invertible even with T < N
    assert 0 <= delta_long < delta_short <= 1           # fewer days -> noisier S -> more shrinkage


# ---------------------------------------------------------------- weights
@pytest.mark.parametrize("solver", [min_variance_weights, min_variance_weights_long_only])
def test_weights_sum_to_one(solver):
    w = solver(factor_covariance(factor_returns(), 3).matrix)
    assert np.isclose(w.sum(), 1.0)


def test_min_variance_is_minimal():
    # Any other fully invested portfolio has at least the predicted variance of w*
    S = sample_covariance(factor_returns())
    w = min_variance_weights(S)
    rng = np.random.default_rng(1)
    for _ in range(200):
        v = w + rng.normal(0, 0.05, len(w))
        v /= v.sum()
        assert w @ S @ w <= v @ S @ v + 1e-15


def test_closed_form_matches_two_asset_formula():
    s1, s2, rho = 0.2, 0.3, 0.25
    S = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert np.allclose(min_variance_weights(S), [w1, 1 - w1])


def test_long_only_weights_are_non_negative_and_optimal():
    S = sample_covariance(factor_returns())
    w = min_variance_weights_long_only(S)
    assert np.all(w >= 0)
    # No better long-only portfolio among random feasible ones
    rng = np.random.default_rng(2)
    for _ in range(200):
        v = rng.dirichlet(np.ones(len(w)))
        assert w @ S @ w <= v @ S @ v + 1e-12


# ---------------------------------------------------------------- backtest
def test_month_end_positions():
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02"])
    assert list(month_end_positions(pd.DatetimeIndex(idx))) == [1, 3, 4]


def test_no_look_ahead():
    # Changing returns after a rebalance date must not change the weights chosen on that date
    R = as_frame(factor_returns())
    strategy = lambda x: min_variance_weights(factor_covariance(x, 2).matrix)
    base = run_backtest(R, strategy, window=252)
    cut = base.weights.index[3]
    altered = R.copy()
    altered.loc[altered.index > cut] *= -3.0
    new = run_backtest(altered, strategy, window=252)
    assert np.allclose(base.weights.loc[:cut], new.weights.loc[:cut])
    assert not np.allclose(base.weights.iloc[5], new.weights.iloc[5])


def test_returns_start_after_first_rebalance_and_costs_reduce_returns():
    R = as_frame(factor_returns())
    res = run_backtest(R, lambda x: equal_weights(x.shape[1]), window=252, cost_bps=10)
    assert res.gross.index[0] > res.weights.index[0]
    assert (res.net <= res.gross + 1e-15).all()
    free = run_backtest(R, lambda x: equal_weights(x.shape[1]), window=252, cost_bps=0)
    assert np.allclose(free.net, free.gross)


def test_buy_and_hold_matches_manual_calculation():
    # Two assets, one rebalance: portfolio wealth is the weighted sum of asset wealth
    dates = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04", "2020-02-05"])
    R = pd.DataFrame({"A": [0.0, 0.0, 0.10, -0.05, 0.02], "B": [0.0, 0.0, -0.02, 0.03, 0.01]}, index=dates)
    res = run_backtest(R, lambda x: np.array([0.6, 0.4]), window=2, cost_bps=0)
    growth = (1 + R.iloc[2:]).cumprod()
    expected_wealth = 0.6 * growth["A"] + 0.4 * growth["B"]
    assert np.allclose((1 + res.gross).cumprod(), expected_wealth)


def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20])   # wealth 1.1, 0.55, 0.66
    assert np.isclose(max_drawdown(r), 0.5)
