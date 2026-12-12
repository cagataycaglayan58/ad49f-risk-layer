"""Statistical checks: is a difference between two strategies real or luck?

Block bootstrap: daily returns are resampled in blocks of consecutive days
(not one day at a time), so volatility clustering and crisis streaks survive the
resampling. BOTH strategies are resampled with the SAME blocks, so the test
compares them on the same simulated history (a paired test).
"""
import numpy as np
import pandas as pd

TD = 252


def block_indices(n, n_reps, block, rng):
    """Circular block bootstrap: n_reps rows of n indices built from random blocks."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_reps, -1)[:, :n]


def sharpe_rows(excess):
    """Annualised Sharpe of each row of a (reps x days) array."""
    return excess.mean(axis=1) / excess.std(axis=1, ddof=1) * np.sqrt(TD)


def max_dd_rows(r):
    equity = np.cumprod(1 + r, axis=1)
    equity = np.concatenate([np.ones((r.shape[0], 1)), equity], axis=1)
    return (equity / np.maximum.accumulate(equity, axis=1) - 1).min(axis=1)


def compare(bt_a, bt_b, n_reps=2000, block=63, seed=42):
    """Difference A minus B in Sharpe and in max drawdown, with 95% intervals.

    A positive max-drawdown difference means A's worst loss is SMALLER.
    'share_better' = fraction of resampled histories in which A beats B.
    """
    rng = np.random.default_rng(seed)
    ra, rb = bt_a["net"].to_numpy(), bt_b["net"].to_numpy()
    xa, xb = ra - bt_a["rf"].to_numpy(), rb - bt_b["rf"].to_numpy()
    idx = block_indices(len(ra), n_reps, block, rng)
    d_sharpe = sharpe_rows(xa[idx]) - sharpe_rows(xb[idx])
    d_mdd = max_dd_rows(ra[idx]) - max_dd_rows(rb[idx])
    obs_sharpe = sharpe_rows(xa[None, :])[0] - sharpe_rows(xb[None, :])[0]
    obs_mdd = max_dd_rows(ra[None, :])[0] - max_dd_rows(rb[None, :])[0]
    lo_s, hi_s = np.percentile(d_sharpe, [2.5, 97.5])
    lo_d, hi_d = np.percentile(d_mdd, [2.5, 97.5])
    return {
        "dSharpe": obs_sharpe, "dSharpe 2.5%": lo_s, "dSharpe 97.5%": hi_s,
        "P(A Sharpe higher)": (d_sharpe > 0).mean(),
        "dMaxDD": obs_mdd, "dMaxDD 2.5%": lo_d, "dMaxDD 97.5%": hi_d,
        "P(A drawdown smaller)": (d_mdd > 0).mean(),
    }


def rolling_windows(bts, names, start, years=3):
    """Sharpe and max drawdown in every calendar window of `years` years."""
    rows = []
    first = pd.Timestamp(start).year + 1  # first full calendar year after warm-up
    last = max(bt.index[-1].year for bt in bts.values())
    for y in range(first, last - years + 2):
        a, b = f"{y}-01-01", f"{y + years - 1}-12-31"
        for name in names:
            seg = bts[name].loc[a:b]
            x = seg["net"] - seg["rf"]
            eq = (1 + seg["net"]).cumprod()
            rows.append({"Window": f"{y}-{y + years - 1}", "Strategy": name,
                         "Sharpe": x.mean() / x.std() * np.sqrt(TD),
                         "Max Drawdown": (eq / eq.cummax() - 1).min()})
    return pd.DataFrame(rows)
