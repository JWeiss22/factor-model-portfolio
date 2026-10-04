"""Statistical factor extraction by principal component analysis of the return covariance."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    """Output of the factor extraction.

    Attributes:
        eigenvalues: Variance of each factor, in descending order (length N).
        explained_ratio: Fraction of total return variance explained by each factor.
        loadings: Eigenvectors, assets x factors. Column k gives each stock's weight on factor k.
        factor_returns: Daily returns of each factor, dates x factors.
    """

    eigenvalues: np.ndarray
    explained_ratio: np.ndarray
    loadings: pd.DataFrame
    factor_returns: pd.DataFrame


def pca_factors(returns: pd.DataFrame) -> PCAResult:
    """Extract statistical factors from a dates x assets return table.

    Steps:
        1. Demean each asset's returns.
        2. Form the sample covariance matrix (N x N).
        3. Eigendecompose it: Sigma = V Lambda V^T. Because Sigma is symmetric and
           positive semi-definite, eigenvalues are real and non-negative and the
           eigenvectors are orthonormal (spectral theorem), so eigh is used.
        4. Sort factors by decreasing variance.
        5. Fix each eigenvector's sign so its loadings sum to a positive number
           (eigenvectors are only defined up to sign).
        6. Factor returns are the projections of demeaned returns onto the eigenvectors.
    """
    X = returns - returns.mean()
    cov = np.cov(X.to_numpy(), rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]

    signs = np.sign(eigenvectors.sum(axis=0))
    signs[signs == 0] = 1.0
    eigenvectors = eigenvectors * signs

    factor_names = [f"PC{k + 1}" for k in range(eigenvectors.shape[1])]
    loadings = pd.DataFrame(eigenvectors, index=returns.columns, columns=factor_names)
    factor_returns = pd.DataFrame(X.to_numpy() @ eigenvectors, index=returns.index, columns=factor_names)

    return PCAResult(
        eigenvalues=eigenvalues,
        explained_ratio=eigenvalues / eigenvalues.sum(),
        loadings=loadings,
        factor_returns=factor_returns,
    )
