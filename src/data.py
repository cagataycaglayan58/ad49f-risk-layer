"""Data pipeline: download once, cache to CSV, reload from cache.

Prices: adjusted close (dividends and coupons included) from yfinance.
Risk-free rate: 13-week T-bill yield (^IRX, in percent per year) -> daily rate.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
PRICES_CSV = DATA / "prices.csv"
RF_CSV = DATA / "riskfree.csv"


def load_prices(tickers, start, end=None, refresh=False):
    if PRICES_CSV.exists() and not refresh:
        prices = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        prices = raw["Close"][tickers]
        DATA.mkdir(exist_ok=True)
        prices.to_csv(PRICES_CSV)
    return prices[tickers].dropna()  # keep only days where every ETF trades


def load_riskfree(index, start, end=None, refresh=False, trading_days=252):
    """Daily risk-free rate aligned to the price dates.

    ^IRX is quoted in percent per year (5.2 = 5.2%). We use yesterday's quote for
    today's cash return, so the rate is always known in advance.
    """
    if RF_CSV.exists() and not refresh:
        irx = pd.read_csv(RF_CSV, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf

        irx = yf.download("^IRX", start=start, end=end, progress=False)["Close"].squeeze()
        DATA.mkdir(exist_ok=True)
        irx.rename("IRX").to_csv(RF_CSV)
    annual = (irx / 100).reindex(index).ffill().shift(1).fillna(0.0)
    return annual / trading_days


def synthetic_prices(tickers, n_days=5000, seed=0):
    """Fake prices with calm and crisis regimes, to test the code offline.

    Crisis days have 3x volatility and negative equity drift, so the risk layers
    have something to react to. NOT used for any reported result.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n_days)
    crisis = np.zeros(n_days, dtype=bool)
    state = False
    for t in range(n_days):  # sticky regime: crises last ~3 months on average
        state = (rng.random() < 0.985) if state else (rng.random() < 0.004)
        crisis[t] = state
    mu_calm = np.array([0.10, 0.03, 0.05]) / 252
    mu_crisis = np.array([-0.40, 0.10, 0.10]) / 252
    vol = np.array([0.14, 0.12, 0.15]) / np.sqrt(252)
    mu = np.where(crisis[:, None], mu_crisis, mu_calm)
    sigma = np.where(crisis[:, None], 3 * vol, vol)
    rets = rng.normal(mu, sigma)
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=tickers[:3])


def synthetic_riskfree(index, annual=0.02, trading_days=252):
    return pd.Series(annual / trading_days, index=index)
