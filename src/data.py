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


def download_prices(tickers: list[str], start: str, end: str, retries: int = 4, pause: float = 3.0) -> pd.DataFrame:
    """Download dividend- and split-adjusted daily closing prices from Yahoo Finance.

    Yahoo rate-limits batch requests, so random tickers can come back empty. Any
    ticker with no data is retried, sequentially and after a growing pause, up to
    `retries` more times. Tickers that still fail are left out of the result.

    Returns a DataFrame indexed by date with one column per successfully downloaded ticker.
    """
    import time

    import yfinance as yf

    got: dict[str, pd.Series] = {}
    remaining = list(tickers)
    for attempt in range(retries + 1):
        if not remaining:
            break
        if attempt:
            time.sleep(pause * attempt)
            print(f"Retry {attempt}: {remaining}")
        data = yf.download(remaining, start=start, end=end, auto_adjust=True, progress=False, threads=False)["Close"]
        if isinstance(data, pd.Series):
            data = data.to_frame(remaining[0])
        for t in remaining:
            if t in data.columns and data[t].notna().any():
                got[t] = data[t]
        remaining = [t for t in remaining if t not in got]
    return pd.DataFrame(got)[[t for t in tickers if t in got]]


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
