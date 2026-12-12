"""Performance and risk metrics on DAILY simple returns.

Conventions (check these against hand calculations, see tests/):
- CAGR: compounded, (final wealth)^(252/n) - 1   (not mean * 252)
- Volatility: daily std * sqrt(252)
- Sharpe: (mean daily excess return * 252) / (daily std * sqrt(252)), excess over T-bills
- Sortino: same numerator, downside deviation sqrt(mean(min(r, 0)^2)) * sqrt(252)
- Max drawdown: worst peak-to-trough fall of the compounded equity curve
- VaR / CVaR 95%: historical, one day, reported as positive loss numbers
"""
import numpy as np
import pandas as pd

TD = 252


def cagr(r):
    wealth = (1 + r).prod()
    return wealth ** (TD / len(r)) - 1


def ann_vol(r):
    return r.std() * np.sqrt(TD)


def sharpe(r):
    vol = ann_vol(r)
    return r.mean() * TD / vol if vol > 0 else np.nan


def sortino(r):
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(TD)
    return r.mean() * TD / downside if downside > 0 else np.nan


def max_drawdown(r):
    equity = (1 + r).cumprod()
    equity = pd.concat([pd.Series([1.0]), equity.reset_index(drop=True)])  # start at 1
    return (equity / equity.cummax() - 1).min()


def var_95(r):
    return -r.quantile(0.05)


def cvar_95(r):
    cutoff = r.quantile(0.05)
    return -r[r <= cutoff].mean()


def summary(bt: pd.DataFrame) -> dict:
    r = bt["net"]
    excess = r - bt["rf"]          # Sharpe and Sortino use returns above the T-bill rate
    mdd = max_drawdown(r)
    c = cagr(r)
    return {
        "CAGR": c,
        "Volatility": ann_vol(r),
        "Sharpe": sharpe(excess),
        "Sortino": sortino(excess),
        "Max Drawdown": mdd,
        "Calmar": c / abs(mdd) if mdd < 0 else np.nan,
        "VaR 95% (1d)": var_95(r),
        "CVaR 95% (1d)": cvar_95(r),
        "Avg Exposure": bt["exposure"].mean(),
        "Annual Turnover": bt["turnover"].mean() * TD,
        "Annual Cost Drag": bt["cost"].mean() * TD,
    }
