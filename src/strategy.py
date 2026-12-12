"""The base signal: the same for every version of the strategy.

All weights here are decided at the CLOSE of day t using data up to t.
The backtest applies them to returns from t+1 onward (see backtest.py).
"""
import numpy as np
import pandas as pd


def trend_weights(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Equal weight across assets that trade above their moving average; cash otherwise.

    Each asset gets 1/N when price > SMA(window), else 0 (that slice sits in cash).
    Before the SMA has enough history the weight is 0.
    """
    sma = prices.rolling(window).mean()
    on = (prices > sma).astype(float)          # NaN SMA -> comparison False -> 0
    return on / prices.shape[1]


def buy_and_hold_weights(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """100% in one ticker, every day."""
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    w[ticker] = 1.0
    return w


def equal_weight(prices: pd.DataFrame) -> pd.DataFrame:
    """1/N in every asset, rebalanced daily."""
    return pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)


def trend_asset_vol_weights(prices, window, target, lookback, trading_days=252):
    """Trend signal with volatility targeting PER ASSET (exploratory, added after experiment 2).

    Each asset's 1/N sleeve is scaled by min(target / its own realised vol, 1),
    so a volatile asset (SPY in a crisis) is cut before it can hurt the total.
    Uses only data up to the close of day t; the backtest lags it one day.
    """
    on = trend_weights(prices, window) * prices.shape[1]          # 1 where the signal is on
    vol = prices.pct_change().rolling(lookback).std() * np.sqrt(trading_days)
    scale = (target / vol).clip(upper=1.0).fillna(0.0)
    return on * scale / prices.shape[1]
