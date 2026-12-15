"""Covariance estimators: sample covariance and the PCA factor-model covariance."""

from dataclasses import dataclass

import numpy as np


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance of a T x N return array (rows are days)."""
    return np.cov(returns, rowvar=False, ddof=1)


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards a scaled identity.

    Sigma_LW = delta * mu * I + (1 - delta) * S, where
        S     = X^T X / T, the sample covariance of the demeaned T x N returns X,
        mu    = tr(S) / N, the average variance (so mu * I has the right overall scale),
        delta = the shrinkage intensity in [0, 1] that minimises the expected squared
                Frobenius distance between Sigma_LW and the true covariance.

    With <A, B> = tr(A B^T) / N and ||A||^2 = <A, A>, the estimated optimal intensity is
        d^2   = ||S - mu I||^2                            (how far S is from the target)
        b^2   = min(d^2, (1/T^2) sum_t ||x_t x_t^T - S||^2)  (sampling noise in S)
        delta = b^2 / d^2.
    Noisy S (large b^2) or S already close to the target (small d^2) push delta up.

    Returns the shrunk covariance and delta.
    """
    X = returns - returns.mean(axis=0)
    T, N = X.shape
    S = X.T @ X / T
    mu = np.trace(S) / N
    target = mu * np.eye(N)

    d2 = np.sum((S - target) ** 2) / N
    # sum_t ||x_t x_t^T - S||_F^2 = sum_t ||x_t||^4 - T ||S||_F^2
    b2_bar = (np.sum(np.sum(X**2, axis=1) ** 2) - T * np.sum(S**2)) / (N * T**2)
    b2 = min(b2_bar, d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return delta * target + (1 - delta) * S, float(delta)


@dataclass
class FactorCovariance:
    """Factor-model covariance Sigma = B F B^T + D.

    Attributes:
        B: N x k loadings (top-k eigenvectors of the sample covariance).
        F: k x k factor covariance (diagonal: PCA factors are uncorrelated in sample).
        D: length-N stock-specific (idiosyncratic) variances.
    """

    B: np.ndarray
    F: np.ndarray
    D: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        return self.B @ self.F @ self.B.T + np.diag(self.D)


def factor_covariance(returns: np.ndarray, k: int, min_specific_var: float = 1e-10) -> FactorCovariance:
    """PCA factor-model covariance from a T x N return array.

    Steps:
        1. Sample covariance S = V Lambda V^T (eigh, since S is symmetric).
        2. Keep the k largest eigenpairs: B = V[:, :k], F = diag(lambda_1..lambda_k).
           The factor returns X V[:, :k] then have covariance exactly F.
        3. Specific variances D_i = S_ii - (B F B^T)_ii, the part of each stock's
           variance the k factors do not explain. Since S_ii = sum_j lambda_j V_ij^2,
           D_i = sum_{j>k} lambda_j V_ij^2 >= 0; it is floored at a tiny positive value
           so Sigma is strictly positive definite.
    The off-diagonal residual covariances are set to zero: that is the modelling
    assumption that removes the noise in the N(N-1)/2 sample cross-covariances.
    """
    S = sample_covariance(returns)
    n = S.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must be between 1 and N-1 = {n - 1}, got {k}")

    eigenvalues, eigenvectors = np.linalg.eigh(S)
    order = np.argsort(eigenvalues)[::-1][:k]
    B = eigenvectors[:, order]
    F = np.diag(eigenvalues[order])

    D = np.diag(S) - np.einsum("ik,kk,ik->i", B, F, B)
    D = np.maximum(D, min_specific_var)
    return FactorCovariance(B=B, F=F, D=D)
