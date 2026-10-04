# Statistical Factor Model and Portfolio Construction

Principal component analysis of daily returns for 44 US large-cap stocks to extract the dominant common drivers of returns, as the basis for factor-based risk estimation and portfolio construction.

## Data

- 44 candidate stocks, 4 from each of the 11 GICS sectors, all listed since before 2010 (see `src/data.py`). EQR was dropped for incomplete price data, leaving 43.
- Daily dividend- and split-adjusted prices from Yahoo Finance, 2010–2026
- Daily log returns $r_{t,i} = \log(P_{t,i} / P_{t-1,i})$

**Limitation:** the universe is chosen from companies that exist today, so it suffers from survivorship bias: firms that failed or were acquired after 2010 are excluded, which overstates historical performance. Removing it requires point-in-time index membership data.

## Method

Stack demeaned returns into a $T \times N$ matrix $\mathbf{X}$ ($T$ days, $N$ stocks) and form the sample covariance

$$\hat{\boldsymbol{\Sigma}} = \frac{1}{T-1}\mathbf{X}^\top\mathbf{X}.$$

$\hat{\boldsymbol{\Sigma}}$ is symmetric positive semi-definite, so it has the eigendecomposition

$$\hat{\boldsymbol{\Sigma}} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top,$$

with real non-negative eigenvalues $\lambda_1 \ge \dots \ge \lambda_N$ and orthonormal eigenvectors (columns of $\mathbf{V}$).

- **Factor loadings:** column $k$ of $\mathbf{V}$ gives each stock's exposure to factor $k$.
- **Factor returns:** $\mathbf{F} = \mathbf{X}\mathbf{V}$, the daily return of each factor. Factor $k$ has variance $\lambda_k$, and different factors are uncorrelated.
- **Explained variance:** factor $k$ accounts for a fraction $\lambda_k / \sum_j \lambda_j$ of total return variance.

**Why factors:** a full covariance matrix for $N$ stocks has $N(N+1)/2$ free parameters (946 for 43 stocks), which is noisy to estimate. If a few factors drive most co-movement, the covariance can be approximated as $\boldsymbol{\Sigma} \approx \mathbf{B}\boldsymbol{\Sigma}_f\mathbf{B}^\top + \mathbf{D}$ (factor exposures $\mathbf{B}$, factor covariance $\boldsymbol{\Sigma}_f$, diagonal idiosyncratic variance $\mathbf{D}$), with far fewer parameters.

## Results

- 43 stocks, 4,189 trading days (January 2010 to August 2026).
- PC1 explains **38.1%** of total return variance; the first 5 factors explain **60.7%**.
- PC1 loads positively on every stock: it is the **market factor**.
- PC2 separates **[your description from step 4]**

![Variance explained](figures/explained_variance.png)

![PC1 loadings](figures/pc1_loadings.png)

![PC2 loadings](figures/pc2_loadings.png)

## Status and roadmap

**Done**
- Data pipeline (download, cleaning, log returns)
- PCA factor extraction with loadings, factor returns and explained variance
- Unit tests on synthetic one-factor data

**Next**
- Factor-based covariance estimate $\mathbf{B}\boldsymbol{\Sigma}_f\mathbf{B}^\top + \mathbf{D}$
- Minimum-variance portfolios, rebalanced monthly out of sample
- Backtest against equal-weight: volatility, Sharpe ratio, maximum drawdown
- Comparison with sample and Ledoit–Wolf shrinkage covariance

## Usage

```bash
pip install -r requirements.txt
python -m pytest
```

Then run `notebooks/01_pca_factors.ipynb`, which downloads the data and regenerates the figures.

## Structure

```
src/data.py        stock universe, price download, cleaning, log returns
src/pca.py         PCA factor extraction
tests/test_pca.py  unit tests on synthetic data
notebooks/         factor analysis
figures/           generated plots
```
