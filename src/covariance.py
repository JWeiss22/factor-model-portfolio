"""Covariance estimators: sample covariance and the PCA factor-model covariance."""

from dataclasses import dataclass

import numpy as np


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance of a T x N return array (rows are days)."""
    return np.cov(returns, rowvar=False, ddof=1)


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
