"""Minimum-variance portfolio weights."""

import numpy as np
from scipy.optimize import minimize


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Global minimum-variance weights, short positions allowed.

    Minimise w^T Sigma w subject to 1^T w = 1. The Lagrangian
    L = w^T Sigma w - gamma (1^T w - 1) gives 2 Sigma w = gamma 1, so w is
    proportional to Sigma^{-1} 1; normalising to sum to 1 gives

        w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1).

    Sigma^{-1} 1 is computed with a linear solve rather than an explicit inverse.
    """
    ones = np.ones(cov.shape[0])
    x = np.linalg.solve(cov, ones)
    return x / x.sum()


def min_variance_weights_long_only(cov: np.ndarray) -> np.ndarray:
    """Minimum-variance weights with w_i >= 0 and 1^T w = 1 (no short positions).

    There is no closed form once the w_i >= 0 constraints bind, so this solves the
    quadratic programme numerically with SLSQP, using the exact gradient 2 Sigma w
    and starting from equal weights.
    """
    n = cov.shape[0]
    result = minimize(
        fun=lambda w: w @ cov @ w,
        jac=lambda w: 2 * cov @ w,
        x0=np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-15, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Long-only optimisation failed: {result.message}")
    w = np.clip(result.x, 0.0, None)
    return w / w.sum()


def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)
