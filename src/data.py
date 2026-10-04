"""Stock universe, price download and return computation."""

import numpy as np
import pandas as pd

# 44 US large caps, 4 per GICS sector, all continuously listed since before 2010.
UNIVERSE: dict[str, str] = {
    "AAPL": "Information Technology", "MSFT": "Information Technology",
    "NVDA": "Information Technology", "ORCL": "Information Technology",
    "GOOGL": "Communication Services", "VZ": "Communication Services",
    "CMCSA": "Communication Services", "DIS": "Communication Services",
    "AMZN": "Consumer Discretionary", "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary", "NKE": "Consumer Discretionary",
    "PG": "Consumer Staples", "KO": "Consumer Staples",
    "PEP": "Consumer Staples", "WMT": "Consumer Staples",
    "JNJ": "Health Care", "PFE": "Health Care",
    "MRK": "Health Care", "UNH": "Health Care",
    "JPM": "Financials", "BAC": "Financials",
    "GS": "Financials", "AXP": "Financials",
    "CAT": "Industrials", "HON": "Industrials",
    "UNP": "Industrials", "LMT": "Industrials",
    "XOM": "Energy", "CVX": "Energy",
    "COP": "Energy", "SLB": "Energy",
    "NEE": "Utilities", "DUK": "Utilities",
    "SO": "Utilities", "D": "Utilities",
    "AMT": "Real Estate", "SPG": "Real Estate",
    "PSA": "Real Estate", "EQR": "Real Estate",
    "APD": "Materials", "SHW": "Materials",
    "NEM": "Materials", "ECL": "Materials",
}


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download dividend- and split-adjusted daily closing prices from Yahoo Finance.

    Returns a DataFrame indexed by date with one column per ticker.
    """
    import yfinance as yf

    prices = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    return prices[tickers]


def clean_prices(prices: pd.DataFrame, max_missing_frac: float = 0.01) -> pd.DataFrame:
    """Drop tickers with too much missing data, then drop any dates that are still incomplete.

    Args:
        prices: Price table, dates x tickers.
        max_missing_frac: A ticker is removed if more than this fraction of its prices are missing.
    """
    missing = prices.isna().mean()
    kept = prices.loc[:, missing <= max_missing_frac]
    return kept.dropna(how="any")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns r_t = log(P_t / P_{t-1}); the first date is dropped."""
    return np.log(prices).diff().dropna(how="any")
