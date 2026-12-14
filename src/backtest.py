"""Rolling-window, monthly-rebalanced out-of-sample backtest and performance metrics."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# A strategy maps a T x N array of past simple returns to N weights summing to 1.
Strategy = Callable[[np.ndarray], np.ndarray]


@dataclass
class BacktestResult:
    """Out-of-sample output of one strategy.

    Attributes:
        gross: Daily portfolio returns before trading costs.
        net: Daily portfolio returns after trading costs.
        weights: Target weights chosen at each rebalance date (dates x assets).
        turnover: sum_i |w_target_i - w_drifted_i| at each rebalance date.
    """

    gross: pd.Series
    net: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series


def month_end_positions(index: pd.DatetimeIndex) -> np.ndarray:
    """Integer positions of the last trading day of each calendar month."""
    periods = index.to_period("M")
    is_last = periods[:-1] != periods[1:]
    return np.flatnonzero(np.append(is_last, True))


def run_backtest(
    returns: pd.DataFrame,
    strategy: Strategy,
    window: int = 504,
    cost_bps: float = 10.0,
) -> BacktestResult:
    """Simulate a strategy out of sample.

    Timing. At the close of each month-end day t (position i), the strategy sees only
    the `window` daily returns ending at t (positions i-window+1 .. i), sets target
    weights, and trades at that close. The weights are then held, without trading,
    from day i+1 to the next month-end. So every return the portfolio earns lies
    strictly after all the data used to choose its weights.

    Holding. Within the month the position is buy-and-hold: each asset's value
    grows by its own returns, so the weights drift. Portfolio return on day t is
    V_t / V_{t-1} - 1 with V_t = sum_i w_i prod_{s<=t}(1 + r_{s,i}).

    Costs. Turnover at a rebalance is sum_i |w_target_i - w_drifted_i| (the first
    rebalance trades from cash, so its turnover is sum_i |w_i|). The cost
    cost_bps/10^4 x turnover is deducted from portfolio value at the rebalance,
    i.e. applied to the first day of the holding period.

    Args:
        returns: Daily simple returns, dates x assets, no missing values.
        strategy: Function from a window x N return array to N weights.
        window: Look-back length in trading days (504 is about 2 years).
        cost_bps: Trading cost in basis points per unit of turnover.
    """
    R = returns.to_numpy()
    dates = returns.index
    n_assets = R.shape[1]
    cost = cost_bps / 1e4

    rebal = [i for i in month_end_positions(dates) if i >= window - 1 and i < len(R) - 1]
    if not rebal:
        raise ValueError("Not enough data for one rebalance with this window.")

    gross = np.full(len(R), np.nan)
    net = np.full(len(R), np.nan)
    weights, turnovers = [], []
    w_drifted = np.zeros(n_assets)  # start in cash

    for j, i in enumerate(rebal):
        w = strategy(R[i - window + 1 : i + 1])
        turnover = np.abs(w - w_drifted).sum()
        weights.append(w)
        turnovers.append(turnover)

        end = rebal[j + 1] if j + 1 < len(rebal) else len(R) - 1
        growth = np.cumprod(1.0 + R[i + 1 : end + 1], axis=0)   # days x assets
        values = growth * w                                      # value of each position
        V = np.concatenate([[w.sum()], values.sum(axis=1)])     # w.sum() == 1
        period_gross = V[1:] / V[:-1] - 1.0

        period_net = period_gross.copy()
        period_net[0] = (1.0 + period_gross[0]) * (1.0 - cost * turnover) - 1.0

        gross[i + 1 : end + 1] = period_gross
        net[i + 1 : end + 1] = period_net
        w_drifted = values[-1] / V[-1]

    first, last = rebal[0] + 1, len(R)
    return BacktestResult(
        gross=pd.Series(gross[first:last], index=dates[first:last]),
        net=pd.Series(net[first:last], index=dates[first:last]),
        weights=pd.DataFrame(weights, index=dates[rebal], columns=returns.columns),
        turnover=pd.Series(turnovers, index=dates[rebal]),
    )


def max_drawdown(daily: pd.Series) -> float:
    """Largest peak-to-trough fall of cumulative wealth, as a positive fraction."""
    wealth = (1.0 + daily).cumprod()
    return float((1.0 - wealth / wealth.cummax()).max())


def performance(result: BacktestResult, net: bool = True) -> dict[str, float]:
    """Annualised metrics from daily out-of-sample returns.

    - Volatility: std of daily returns x sqrt(252).
    - Return: geometric, (prod(1 + r))^(252 / days) - 1.
    - Sharpe: mean / std x sqrt(252), with a zero risk-free rate.
    - Turnover: mean turnover per monthly rebalance, excluding the initial purchase.
    """
    r = result.net if net else result.gross
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return {
        "Ann. return": (1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0,
        "Ann. volatility": vol,
        "Sharpe": r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS),
        "Max drawdown": max_drawdown(r),
        "Monthly turnover": result.turnover.iloc[1:].mean(),
    }
