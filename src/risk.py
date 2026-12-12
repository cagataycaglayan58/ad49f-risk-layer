"""Risk layers. Each one takes the base weights and returns a scaled version.

Every layer computes ONE exposure multiplier per day from the BASE strategy's
past returns (known at the close of day t) and multiplies all base weights by it.
Nothing here looks at future returns; the one-day lag is applied in backtest.py.

Inputs:
    base_w   : base strategy weights (from strategy.trend_weights)
    base_bt  : backtest of the base strategy with zero costs (backtest.strategy_returns)
"""
import numpy as np
import pandas as pd


def no_control(base_w, base_bt, **_):
    return base_w.copy()


def vol_targeting(base_w, base_bt, target, lookback, max_lev, trading_days=252):
    """Scale exposure so the strategy runs at roughly `target` annual volatility.

    When markets get calm the scale rises (capped at max_lev); when volatility
    spikes (2008, 2020, 2022) the scale falls and the strategy de-risks.
    """
    realised = base_bt["net"].rolling(lookback).std() * np.sqrt(trading_days)
    scale = (target / realised).clip(upper=max_lev)
    scale = scale.replace([np.inf, -np.inf], max_lev).fillna(0.0)
    return base_w.mul(scale, axis=0)


def fractional_kelly(base_w, base_bt, fraction, lookback, max_lev):
    """Exposure = fraction * mu / sigma^2, estimated on trailing daily EXCESS returns.

    Kelly for one return stream: f* = mu_excess / sigma^2. Both are daily, so the
    ratio is unit-free. A negative estimate means 'stay out' (exposure 0).
    """
    excess = base_bt["net"] - base_bt["rf"]
    mu = excess.rolling(lookback).mean()
    var = excess.rolling(lookback).var()
    f = (fraction * mu / var).clip(lower=0.0, upper=max_lev)
    f = f.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return base_w.mul(f, axis=0)


def drawdown_derisk(base_w, base_bt, rules):
    """Cut exposure while the base strategy is in a drawdown.

    rules: list of (threshold, multiplier), e.g. [(-0.10, 0.5), (-0.20, 0.25)]
    = half exposure below a -10% drawdown, a quarter below -20%.
    The drawdown is measured on the BASE strategy, so exposure comes back as
    soon as the underlying signal recovers (no 'stuck in cash forever' problem).
    """
    equity = (1 + base_bt["net"]).cumprod()
    dd = equity / equity.cummax() - 1
    scale = pd.Series(1.0, index=dd.index)
    for threshold, mult in sorted(rules, reverse=True):  # -0.10 first, then -0.20
        scale[dd <= threshold] = mult
    return base_w.mul(scale, axis=0)
