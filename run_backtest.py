"""Out-of-sample minimum-variance backtest: sample vs PCA factor-model covariance.

Usage:
    python run_backtest.py              # real data (downloads once, then uses data/prices.csv)
    python run_backtest.py --synthetic  # synthetic data, for checking the pipeline offline

Writes results/performance.md, results/k_sensitivity.md, results/window_sensitivity.md,
figures/cumulative_returns.png and figures/k_sensitivity.png.
"""

import argparse
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import performance, run_backtest
from src.covariance import factor_covariance, ledoit_wolf_covariance, sample_covariance
from src.data import UNIVERSE, clean_prices, download_prices
from src.portfolio import equal_weights, min_variance_weights, min_variance_weights_long_only

ROOT = Path(__file__).parent
START, END = "2010-01-01", "2026-09-01"   # same sample as notebooks/01_pca_factors.ipynb
WINDOW = 504                              # 2-year look-back, in trading days
K = 5                                     # headline number of factors, fixed before looking at results
COST_BPS = 10.0                           # trading cost per unit of turnover

# Chart colours (benchmark in neutral grey; strategies in fixed categorical order)
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
GREY, BLUE, ORANGE, AQUA = "#8a8a8a", "#257de0", "#f47230", "#00b894"


# ---------------------------------------------------------------- data
def load_returns(synthetic: bool) -> pd.DataFrame:
    """Daily simple returns, dates x stocks."""
    if synthetic:
        return synthetic_returns()
    # Cached prices are kept; only tickers missing from the cache are (re)downloaded,
    # so a run after a partial failure fills in the gaps instead of starting over.
    cache = ROOT / "data" / "prices.csv"
    prices = pd.read_csv(cache, index_col=0, parse_dates=True) if cache.exists() else pd.DataFrame()
    prices = prices.loc[:, prices.notna().any()] if not prices.empty else prices
    missing = [t for t in UNIVERSE if t not in prices.columns]
    if missing:
        print(f"Downloading {len(missing)} tickers: {missing}")
        new = download_prices(missing, start=START, end=END)
        prices = pd.concat([prices, new], axis=1) if not prices.empty else new
        cache.parent.mkdir(exist_ok=True)
        prices.to_csv(cache)
    prices = prices[[t for t in UNIVERSE if t in prices.columns]]
    prices = clean_prices(prices)
    print(f"Universe: {prices.shape[1]} stocks, dropped: {sorted(set(UNIVERSE) - set(prices.columns)) or 'none'}")
    return prices.pct_change().dropna(how="any")


def synthetic_returns(n_days: int = 4189, n_assets: int = 43, seed: int = 1) -> pd.DataFrame:
    """Market + 3 sector-like factors + idiosyncratic noise with heterogeneous volatility."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.010, n_days)
    sectors = rng.normal(0, 0.006, (n_days, 3))
    beta = rng.uniform(0.5, 1.5, n_assets)
    sector_load = rng.normal(0, 1, (n_assets, 3)) * (rng.random((n_assets, 3)) < 0.4)
    idio = rng.normal(0, 1, (n_days, n_assets)) * rng.uniform(0.006, 0.02, n_assets)
    r = np.outer(market, beta) + sectors @ sector_load.T + idio
    dates = pd.bdate_range("2010-01-05", periods=n_days)
    return pd.DataFrame(r, index=dates, columns=[f"S{i:02d}" for i in range(n_assets)])


# ---------------------------------------------------------------- strategies
def ew(window: np.ndarray) -> np.ndarray:
    return equal_weights(window.shape[1])


def mv_sample(window: np.ndarray, long_only: bool = False) -> np.ndarray:
    cov = sample_covariance(window)
    return min_variance_weights_long_only(cov) if long_only else min_variance_weights(cov)


def mv_factor(window: np.ndarray, k: int = K, long_only: bool = False) -> np.ndarray:
    cov = factor_covariance(window, k).matrix
    return min_variance_weights_long_only(cov) if long_only else min_variance_weights(cov)


def mv_lw(window: np.ndarray, long_only: bool = False) -> np.ndarray:
    cov, _ = ledoit_wolf_covariance(window)
    return min_variance_weights_long_only(cov) if long_only else min_variance_weights(cov)


STRATEGIES = {
    "Equal weight": ew,
    "Min-var, sample cov": mv_sample,
    f"Min-var, factor cov (k={K})": mv_factor,
    "Min-var, Ledoit-Wolf": mv_lw,
    "Min-var long-only, sample cov": partial(mv_sample, long_only=True),
    f"Min-var long-only, factor cov (k={K})": partial(mv_factor, long_only=True),
    "Min-var long-only, Ledoit-Wolf": partial(mv_lw, long_only=True),
}


# ---------------------------------------------------------------- reporting
def fmt_table(df: pd.DataFrame) -> str:
    """Markdown table with percentages for return, volatility and drawdown."""
    out = df.copy()
    for col in out.columns:
        if col in ("Sharpe", "Sharpe (gross)", "Monthly turnover"):
            out[col] = out[col].map(lambda x: f"{x:.2f}")
        else:
            out[col] = out[col].map(lambda x: f"{x:.1%}")
    index_name = " / ".join(n for n in out.index.names if n) or "Strategy"
    lines = [f"| {index_name} | " + " | ".join(out.columns) + " |",
             "|---|" + "---:|" * len(out.columns)]
    for idx, row in out.iterrows():
        label = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=9)


def plot_cumulative(results: dict, path: Path):
    spec = {  # colour, line style
        "Equal weight": (GREY, "-"),
        "Min-var, sample cov": (BLUE, "-"),
        f"Min-var, factor cov (k={K})": (ORANGE, "-"),
        "Min-var long-only, sample cov": (BLUE, "--"),
        f"Min-var long-only, factor cov (k={K})": (ORANGE, "--"),
        "Min-var, Ledoit-Wolf": (AQUA, "-"),
        "Min-var long-only, Ledoit-Wolf": (AQUA, "--"),
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, res in results.items():
        colour, ls = spec[name]
        wealth = (1 + res.net).cumprod()
        ax.plot(wealth.index, wealth, color=colour, linestyle=ls, linewidth=2 if ls == "-" else 1.6, label=name)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(plt.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("Growth of 1 (log scale)", color=INK_2)
    ax.set_title(f"Out-of-sample cumulative return after {COST_BPS:g} bp costs, monthly rebalancing",
                 color=INK, loc="left", fontsize=12)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_k_sensitivity(ks, factor_vols, sample_vol, lw_vol, ew_vol, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, np.array(factor_vols) * 100, "o-", color=ORANGE, linewidth=2, markersize=7, label="Min-var, factor cov")
    ax.axhline(sample_vol * 100, color=BLUE, linewidth=2, label="Min-var, sample cov")
    ax.axhline(lw_vol * 100, color=AQUA, linewidth=2, label="Min-var, Ledoit-Wolf")
    ax.axhline(ew_vol * 100, color=GREY, linewidth=2, label="Equal weight")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of factors k", color=INK_2)
    ax.set_ylabel("Realised annualised volatility (%)", color=INK_2)
    ax.set_title("Out-of-sample volatility vs number of factors (shorts allowed, after costs)",
                 color=INK, loc="left", fontsize=12)
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="use synthetic data instead of Yahoo Finance")
    args = parser.parse_args()

    returns = load_returns(args.synthetic)
    tag = "_synthetic" if args.synthetic else ""
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    # 1. Headline comparison
    results = {name: run_backtest(returns, f, window=WINDOW, cost_bps=COST_BPS) for name, f in STRATEGIES.items()}
    rows = {}
    for name, res in results.items():
        net, gross = performance(res, net=True), performance(res, net=False)
        rows[name] = {**net, "Sharpe (gross)": gross["Sharpe"]}
    table = pd.DataFrame(rows).T[["Ann. return", "Ann. volatility", "Sharpe", "Sharpe (gross)", "Max drawdown", "Monthly turnover"]]
    oos = next(iter(results.values())).net.index
    header = (f"Out of sample {oos[0].date()} to {oos[-1].date()} ({len(oos)} days), {returns.shape[1]} stocks, "
              f"{WINDOW}-day window, monthly rebalancing. Net of {COST_BPS:g} bp per unit of turnover "
              f"except 'Sharpe (gross)'. Sharpe uses a zero risk-free rate.\n\n")
    (ROOT / "results" / f"performance{tag}.md").write_text(header + fmt_table(table) + "\n")
    plot_cumulative(results, ROOT / "figures" / f"cumulative_returns{tag}.png")

    # 2. Sensitivity to k (shorts allowed)
    ks = list(range(1, 11))
    k_rows = {}
    for k in ks:
        res = run_backtest(returns, partial(mv_factor, k=k), window=WINDOW, cost_bps=COST_BPS)
        k_rows[k] = performance(res)
    k_table = pd.DataFrame(k_rows).T
    k_table.index.name = "k"
    (ROOT / "results" / f"k_sensitivity{tag}.md").write_text(
        "Min-var with factor covariance, shorts allowed, after costs.\n\n" + fmt_table(k_table) + "\n")
    plot_k_sensitivity(ks, k_table["Ann. volatility"], table.loc["Min-var, sample cov", "Ann. volatility"],
                       table.loc["Min-var, Ledoit-Wolf", "Ann. volatility"],
                       table.loc["Equal weight", "Ann. volatility"], ROOT / "figures" / f"k_sensitivity{tag}.png")

    # 3. Sensitivity to look-back window (shorts allowed)
    w_rows = {}
    for window in (252, 504, 756):
        for name, f in [("Min-var, sample cov", mv_sample), (f"Min-var, factor cov (k={K})", mv_factor),
                        ("Min-var, Ledoit-Wolf", mv_lw)]:
            w_rows[(window, name)] = performance(run_backtest(returns, f, window=window, cost_bps=COST_BPS))
    w_table = pd.DataFrame(w_rows).T
    w_table.index.names = ["Window (days)", "Strategy"]
    (ROOT / "results" / f"window_sensitivity{tag}.md").write_text(
        "Shorts allowed, after costs. Each window starts trading at a different date, "
        "so compare rows within a window.\n\n" + fmt_table(w_table) + "\n")

    # Write the tables into the README between the RESULTS markers (real data only)
    if not args.synthetic:
        readme = ROOT / "README.md"
        text = readme.read_text()
        start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        block = (f"{start}\n{header}{fmt_table(table)}\n\n**Sensitivity to the number of factors k**\n\n"
                 f"{fmt_table(k_table[['Ann. volatility', 'Sharpe', 'Monthly turnover']])}\n\n"
                 f"**Sensitivity to the look-back window**\n\n{fmt_table(w_table[['Ann. volatility', 'Sharpe', 'Monthly turnover']])}\n{end}")
        if start in text and end in text:
            text = text[: text.index(start)] + block + text[text.index(end) + len(end):]
            readme.write_text(text)

    # Average Ledoit-Wolf shrinkage intensity across rebalance dates (headline window)
    from src.backtest import month_end_positions
    R = returns.to_numpy()
    deltas = [ledoit_wolf_covariance(R[i - WINDOW + 1 : i + 1])[1]
              for i in month_end_positions(returns.index) if WINDOW - 1 <= i < len(R) - 1]
    print(f"Ledoit-Wolf shrinkage intensity: mean {np.mean(deltas):.3f}, range {min(deltas):.3f}-{max(deltas):.3f}")

    # Console summary
    pd.set_option("display.width", 160)
    print(header)
    print(fmt_table(table))
    print("\nk sensitivity:\n" + fmt_table(k_table[["Ann. volatility", "Sharpe", "Monthly turnover"]]))
    fv = table.loc[f"Min-var, factor cov (k={K})", "Ann. volatility"]
    ev = table.loc["Equal weight", "Ann. volatility"]
    print(f"\nHeadline: {fv:.1%} vs {ev:.1%} annualised volatility "
          f"({1 - fv / ev:.0%} lower than equal weight)")


if __name__ == "__main__":
    main()
