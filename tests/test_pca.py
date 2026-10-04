import numpy as np
import pandas as pd

from src.data import clean_prices, log_returns
from src.pca import pca_factors


def one_factor_returns(n_days: int = 2000, n_assets: int = 20, seed: int = 0):
    """Synthetic returns r = beta * f + noise, with one common factor f."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, n_assets)
    f = rng.normal(0, 0.01, n_days)
    noise = rng.normal(0, 0.003, (n_days, n_assets))
    returns = np.outer(f, beta) + noise
    return pd.DataFrame(returns, columns=[f"S{i}" for i in range(n_assets)]), beta


def test_first_factor_recovers_market_exposures():
    returns, beta = one_factor_returns()
    result = pca_factors(returns)
    # PC1 loadings should be proportional to the true betas
    corr = np.corrcoef(result.loadings["PC1"], beta)[0, 1]
    assert corr > 0.99
    assert result.explained_ratio[0] > 0.8


def test_eigen_structure():
    returns, _ = one_factor_returns()
    result = pca_factors(returns)
    V = result.loadings.to_numpy()
    assert np.allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-10)      # orthonormal loadings
    assert np.all(np.diff(result.eigenvalues) <= 1e-15)               # sorted descending
    assert np.isclose(result.explained_ratio.sum(), 1.0)              # ratios sum to 1
    assert result.loadings["PC1"].sum() > 0                           # sign convention


def test_factor_returns_have_eigenvalue_variances():
    returns, _ = one_factor_returns()
    result = pca_factors(returns)
    variances = result.factor_returns.var(ddof=1).to_numpy()
    assert np.allclose(variances, result.eigenvalues, rtol=1e-8)


def test_clean_and_returns():
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0, 103.0], "B": [50.0, np.nan, np.nan, 52.0]})
    cleaned = clean_prices(prices, max_missing_frac=0.25)
    assert list(cleaned.columns) == ["A"]
    r = log_returns(cleaned)
    assert np.isclose(r.iloc[0, 0], np.log(101 / 100))
