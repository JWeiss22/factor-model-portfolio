# Statistical Factor Model and Portfolio Construction

Principal component analysis of daily returns for 43 US large-cap stocks, used to build a factor-model covariance estimate and test it out of sample: do minimum-variance portfolios built from the factor covariance deliver lower realised risk than those built from the sample covariance, and than an equal-weight benchmark, after trading costs?

## Data

- 44 candidate stocks, 4 from each of the 11 GICS sectors, all listed since before 2010 (see `src/data.py`). EQR was dropped for incomplete price data, leaving 43.
- Daily dividend- and split-adjusted prices from Yahoo Finance, 2010–2026
- Daily log returns $r_{t,i} = \log(P_{t,i} / P_{t-1,i})$ for the PCA; daily simple returns $P_{t,i}/P_{t-1,i} - 1$ for the backtest, because simple returns aggregate across assets ($r_p = \sum_i w_i r_i$) and log returns do not.

### Survivorship bias

**Read every result below with this in mind.** The 43 stocks are today's large caps, chosen in 2026 with hindsight. Firms that were large in 2010 and later collapsed, were acquired or left the index are absent, so the universe is made of winners. This flatters every strategy, equal weight included, and inflates absolute returns and Sharpe ratios. The comparison *between* strategies on the same universe is more informative than any absolute number, and the headline metric is volatility, which depends less on picking winners than returns do. Removing the bias needs point-in-time index membership data, including delisted stocks.

## Method

### 1. PCA factors

Stack demeaned returns into a $T \times N$ matrix $\mathbf{X}$ ($T$ days, $N$ stocks) and form the sample covariance

$$\hat{\boldsymbol{\Sigma}} = \frac{1}{T-1}\mathbf{X}^\top\mathbf{X}.$$

$\hat{\boldsymbol{\Sigma}}$ is symmetric positive semi-definite, so it has the eigendecomposition

$$\hat{\boldsymbol{\Sigma}} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top,$$

with real non-negative eigenvalues $\lambda_1 \ge \dots \ge \lambda_N$ and orthonormal eigenvectors (columns of $\mathbf{V}$).

- **Factor loadings:** column $k$ of $\mathbf{V}$ gives each stock's exposure to factor $k$.
- **Factor returns:** $\mathbf{X}\mathbf{V}$, the daily return of each factor. Factor $k$ has variance $\lambda_k$, and different factors are uncorrelated.
- **Explained variance:** factor $k$ accounts for a fraction $\lambda_k / \sum_j \lambda_j$ of total return variance.

### 2. Factor-model covariance

A full covariance matrix for $N$ stocks has $N(N+1)/2$ free parameters (946 for 43 stocks), estimated here from 504 days, so it is noisy. The factor model keeps only the $k$ largest eigenpairs:

$$\boldsymbol{\Sigma}_{\text{factor}} = \mathbf{B}\mathbf{F}\mathbf{B}^\top + \mathbf{D},$$

- $\mathbf{B} = \mathbf{V}_{:,1:k}$ ($N \times k$ loadings)
- $\mathbf{F} = \operatorname{diag}(\lambda_1, \dots, \lambda_k)$, the factor covariance (diagonal because PCA factors are uncorrelated in sample)
- $\mathbf{D} = \operatorname{diag}(d_1,\dots,d_N)$, stock-specific variances $d_i = \hat\Sigma_{ii} - (\mathbf{B}\mathbf{F}\mathbf{B}^\top)_{ii} = \sum_{j>k}\lambda_j V_{ij}^2 \ge 0$

So each stock's total variance matches the sample, but all residual cross-covariances are set to zero. That is the assumption that removes the estimation noise. With every $d_i > 0$, $\boldsymbol{\Sigma}_{\text{factor}}$ is positive definite (for any $\mathbf{x} \ne 0$, $\mathbf{x}^\top\mathbf{B}\mathbf{F}\mathbf{B}^\top\mathbf{x} \ge 0$ and $\mathbf{x}^\top\mathbf{D}\mathbf{x} > 0$), so it is always invertible, even when $T < N$.

### 3. Ledoit–Wolf shrinkage covariance

A third estimator pulls the sample covariance $\mathbf{S}$ towards a simple, stable target instead of imposing a factor structure:

$$\boldsymbol{\Sigma}_{\text{LW}} = \delta\,\mu\mathbf{I} + (1-\delta)\,\mathbf{S}, \qquad \mu = \operatorname{tr}(\mathbf{S})/N.$$

$\mu\mathbf{I}$ (every stock has the average variance, no correlations) is badly biased but has no estimation noise; $\mathbf{S}$ is unbiased but noisy. The intensity $\delta \in [0, 1]$ is chosen from the data to minimise the expected squared Frobenius distance to the true covariance (Ledoit and Wolf, 2004): it grows when $\mathbf{S}$ is noisy (few days per stock) and shrinks when $\mathbf{S}$ is far from the target. The implementation in `src/covariance.py` is checked against scikit-learn in the tests.

### 4. Minimum-variance weights

Minimise the predicted variance $\mathbf{w}^\top\boldsymbol{\Sigma}\mathbf{w}$ subject to $\mathbf{1}^\top\mathbf{w} = 1$. Setting the gradient of the Lagrangian $\mathbf{w}^\top\boldsymbol{\Sigma}\mathbf{w} - \gamma(\mathbf{1}^\top\mathbf{w} - 1)$ to zero gives $2\boldsymbol{\Sigma}\mathbf{w} = \gamma\mathbf{1}$, so $\mathbf{w} \propto \boldsymbol{\Sigma}^{-1}\mathbf{1}$, and normalising:

$$\mathbf{w}^* = \frac{\boldsymbol{\Sigma}^{-1}\mathbf{1}}{\mathbf{1}^\top\boldsymbol{\Sigma}^{-1}\mathbf{1}}.$$

This allows short positions. A **long-only** version adds $w_i \ge 0$; it has no closed form, so it is solved as a quadratic programme (SciPy SLSQP with the exact gradient $2\boldsymbol{\Sigma}\mathbf{w}$).

### 5. Out-of-sample backtest

- **Rebalancing:** at the close of the last trading day of each month, estimate all three covariances from the previous **504 trading days (about 2 years)** only, and set new weights.
- **Holding:** hold from the next trading day to the next month-end, buy-and-hold (weights drift with prices). Every return the portfolio earns therefore comes strictly after all the data used to choose it; `tests/test_backtest.py::test_no_look_ahead` checks this by changing future returns and confirming past weights do not change.
- **Benchmark:** equal weight, rebalanced back to $1/N$ monthly.
- **Turnover:** $\sum_i |w^{\text{new}}_i - w^{\text{drifted}}_i|$ at each rebalance.
- **Costs:** 10 bp per unit of turnover, deducted at each rebalance.
- **Metrics** from daily out-of-sample returns: annualised volatility $\sigma_{\text{daily}}\sqrt{252}$ (the headline), geometric annual return, Sharpe ratio (zero risk-free rate), maximum drawdown and average monthly turnover.
- **Choice of k:** the headline uses $k = 5$, fixed before running the backtest. Results for $k = 1, \dots, 10$ and for 1-, 2- and 3-year windows are reported as robustness checks rather than used to pick the best setting.

## Results

### PCA factors (full sample)

- 43 stocks, 4,189 trading days (January 2010 to August 2026).
- PC1 explains **38.1%** of total return variance; the first 5 factors explain **60.7%**.
- PC1 loads positively on every stock: it is the **market factor**.
- PC2 separates large-cap technology and internet stocks (NVDA, AMZN, GOOGL, MSFT, AAPL, ORCL; negative loadings) from energy (CVX, COP, SLB, XOM) and, more weakly, utilities and other defensive sectors (positive loadings): a **growth-versus-value** factor.

![Variance explained](figures/explained_variance.png)

![PC1 loadings](figures/pc1_loadings.png)

![PC2 loadings](figures/pc2_loadings.png)

### Out-of-sample minimum-variance portfolios

<!-- RESULTS:START -->
Out of sample 2012-02-01 to 2026-08-31 (3666 days), 43 stocks, 504-day window, monthly rebalancing. Net of 10 bp per unit of turnover except 'Sharpe (gross)'. Sharpe uses a zero risk-free rate.

| Strategy | Ann. return | Ann. volatility | Sharpe | Sharpe (gross) | Max drawdown | Monthly turnover |
|---|---:|---:|---:|---:|---:|---:|
| Equal weight | 16.0% | 15.0% | 1.06 | 1.07 | 34.0% | 0.04 |
| Min-var, sample cov | 9.1% | 13.0% | 0.73 | 0.77 | 31.3% | 0.44 |
| Min-var, factor cov (k=5) | 6.6% | 14.2% | 0.52 | 0.55 | 34.0% | 0.36 |
| Min-var, Ledoit-Wolf | 9.4% | 12.8% | 0.76 | 0.80 | 31.4% | 0.37 |
| Min-var long-only, sample cov | 9.5% | 12.8% | 0.77 | 0.79 | 31.4% | 0.15 |
| Min-var long-only, factor cov (k=5) | 8.9% | 13.0% | 0.72 | 0.73 | 33.0% | 0.14 |
| Min-var long-only, Ledoit-Wolf | 9.8% | 12.7% | 0.80 | 0.82 | 31.4% | 0.15 |

**Sensitivity to the number of factors k**

| k | Ann. volatility | Sharpe | Monthly turnover |
|---|---:|---:|---:|
| 1 | 16.4% | 0.26 | 0.17 |
| 2 | 15.5% | 0.45 | 0.24 |
| 3 | 14.5% | 0.48 | 0.33 |
| 4 | 14.3% | 0.55 | 0.35 |
| 5 | 14.2% | 0.52 | 0.36 |
| 6 | 14.2% | 0.55 | 0.41 |
| 7 | 14.2% | 0.60 | 0.44 |
| 8 | 14.1% | 0.65 | 0.48 |
| 9 | 13.8% | 0.67 | 0.49 |
| 10 | 13.8% | 0.72 | 0.52 |

**Sensitivity to the look-back window**

| Window (days) / Strategy | Ann. volatility | Sharpe | Monthly turnover |
|---|---:|---:|---:|
| 252 / Min-var, sample cov | 12.7% | 0.87 | 0.86 |
| 252 / Min-var, factor cov (k=5) | 13.3% | 0.76 | 0.58 |
| 252 / Min-var, Ledoit-Wolf | 12.3% | 0.93 | 0.61 |
| 504 / Min-var, sample cov | 13.0% | 0.73 | 0.44 |
| 504 / Min-var, factor cov (k=5) | 14.2% | 0.52 | 0.36 |
| 504 / Min-var, Ledoit-Wolf | 12.8% | 0.76 | 0.37 |
| 756 / Min-var, sample cov | 13.4% | 0.75 | 0.32 |
| 756 / Min-var, factor cov (k=5) | 14.9% | 0.56 | 0.30 |
| 756 / Min-var, Ledoit-Wolf | 13.3% | 0.77 | 0.28 |
<!-- RESULTS:END -->

**Interpretation.** Minimum-variance portfolios lower realised volatility against equal weight (15.0%) with every estimator. Ledoit–Wolf shrinkage gives the lowest: 12.8% with shorts allowed and 12.7% long-only (15% below equal weight), against 13.0% and 12.8% for the sample covariance. The PCA factor covariance does worst: 14.2% with shorts allowed and 13.0% long-only.

Two checks point to the same reason. Volatility falls steadily as k rises (16.4% at k = 1 to 13.8% at k = 10) without reaching the sample covariance's 13.0%, so the residual correlations the factor model sets to zero are real structure, not noise. The gap also narrows as the window shortens (1.5 percentage points at 3 years, 1.2 at 2 years, 0.6 at 1 year). That is expected if the factor model's benefit is lower estimation error, which matters most with few observations per parameter. With about 12 daily observations per stock in a 2-year window, the sample covariance of 43 stocks is already estimated well enough.

**Ledoit–Wolf.** The estimated shrinkage intensity is small, δ = 0.039 on average (range 0.017–0.085), so the optimal estimator stays close to the sample covariance. Together with the k sweep, this locates the factor model's problem: with two years of data the sample covariance has little noise to remove, so a light correction helps, while the factor model's strong structure adds more bias than it removes noise. The margin of Ledoit–Wolf over the sample covariance is small (0.1–0.2 percentage points) and has not been tested for statistical significance.

The long-only constraint helps every estimator: lower volatility, a higher Sharpe ratio and about a third of the turnover, consistent with the constraint acting as regularisation on extreme weights (Jagannathan and Ma, 2003). Equal weight has the highest return and Sharpe ratio (1.06), which reflects the survivorship-biased universe rather than a weakness of minimum variance; volatility is the quantity this test compares.

![Cumulative returns](figures/cumulative_returns.png)

![Volatility vs k](figures/k_sensitivity.png)

## Status and roadmap

**Done**
- Data pipeline (download, cleaning, returns)
- PCA factor extraction with loadings, factor returns and explained variance
- Factor-model covariance $\mathbf{B}\mathbf{F}\mathbf{B}^\top + \mathbf{D}$ and Ledoit–Wolf shrinkage covariance
- Minimum-variance portfolios (shorts allowed and long-only), rebalanced monthly out of sample against equal weight, after costs
- Unit tests: factor recovery, positive definiteness, weights summing to 1, optimality, no look-ahead, buy-and-hold accounting

**Next**
- Time-varying covariance (shrinkage combined with GARCH-type volatility models)
- Survivorship-free universe from point-in-time index membership
- Risk-free rate in the Sharpe ratio

## Usage

```bash
pip install -r requirements.txt
python -m pytest                     # unit tests
python run_backtest.py               # backtest: downloads prices once to data/, writes results/ and figures/
python run_backtest.py --synthetic   # same pipeline on synthetic data, no download
```

`notebooks/01_pca_factors.ipynb` reproduces the PCA figures.

## Structure

```
src/data.py              stock universe, price download, cleaning, log returns
src/pca.py               PCA factor extraction
src/covariance.py        sample, factor-model and Ledoit–Wolf covariance
src/portfolio.py         minimum-variance weights (closed form and long-only)
src/backtest.py          rolling monthly backtest, costs and performance metrics
run_backtest.py          runs the comparison and writes tables and figures
tests/                   unit tests on synthetic data
notebooks/               factor analysis
results/                 backtest tables (markdown)
figures/                 generated plots
```
