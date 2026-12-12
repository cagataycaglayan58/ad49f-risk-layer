"""Backtest engine.

Timing rule (avoids look-ahead bias):
    weights decided at the close of day t  ->  held during day t+1
    position_{t+1} = weight_t,  return_{t+1} = sum(position * asset_return) + cash * rf

Cash: whatever is not invested (1 - exposure) earns the 3-month T-bill rate.

Turnover and costs: during a day, prices move and the weights drift away from
their targets. Turnover is the trade needed to go from the DRIFTED weights back
to the new targets, so even a constant-weight portfolio pays for rebalancing.
Every unit traded costs `cost_bps` (one-way).
"""
import pandas as pd


def strategy_returns(weights, asset_rets, cost_bps, rf=None):
    if rf is None:
        rf = pd.Series(0.0, index=asset_rets.index)
    positions = weights.shift(1).fillna(0.0)          # held during each day
    exposure = positions.sum(axis=1)
    gross = (positions * asset_rets).sum(axis=1) + (1 - exposure) * rf

    # weights at the END of each day, after prices moved
    drifted = positions * (1 + asset_rets)
    drifted = drifted.div(1 + gross, axis=0)
    turnover = (positions - drifted.shift(1).fillna(0.0)).abs().sum(axis=1)

    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({
        "gross": gross,
        "cost": cost,
        "net": gross - cost,
        "rf": rf,
        "turnover": turnover,
        "exposure": exposure,
    })
