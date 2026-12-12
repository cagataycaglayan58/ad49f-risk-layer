"""Robustness checks on the main results (run after run.py; uses the cached data).

    python robustness.py

1. Block bootstrap: are the Sharpe and drawdown differences statistically real?
2. Walk-forward: choose the moving-average window each year using ONLY the
   previous five years, trade it for the next year, and compare with the fixed
   200-day window.
3. Rolling three-year windows: how often does each layer beat its base?

Outputs: results/bootstrap.csv, results/walkforward.csv, results/rolling_windows.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from run import BENCH, COMBO, SPYX, TREND, build_all
from src import config as C
from src.data import load_prices, load_riskfree
from src.metrics import summary
from src.stats import compare, rolling_windows

OUT = Path(__file__).resolve().parent / "results"
PAIRS = [  # (A, B): is A better than B?
    (TREND[1], TREND[0]), (TREND[2], TREND[0]), (TREND[3], TREND[0]), (COMBO, TREND[0]),
    (SPYX[1], SPYX[0]), (SPYX[2], SPYX[0]), (SPYX[3], SPYX[0]),
    (TREND[0], BENCH[0]), (COMBO, BENCH[0]),
]
SMA_GRID = (100, 150, 200, 250)


def bootstrap(bts, start, split):
    rows = []
    for period, a, b in [("Out-of-sample", split, None), ("Full period", start, None)]:
        for x, y in PAIRS:
            res = compare(bts[x].loc[a:b], bts[y].loc[a:b])
            rows.append({"Period": period, "A": x, "B": y, **res})
    return pd.DataFrame(rows)


def walk_forward(prices, rf, first_year=2012, lookback_years=5):
    by_sma = {w: build_all(prices, rf, sma=w, include_spy=False) for w in SMA_GRID}
    rows, pieces = [], {TREND[0]: [], COMBO: []}
    last = prices.index[-1].year
    for y in range(first_year, last + 1):
        train = (f"{y - lookback_years}-01-01", f"{y - 1}-12-31")
        for name in pieces:
            scores = {w: summary(by_sma[w][name].loc[train[0]:train[1]])["Sharpe"] for w in SMA_GRID}
            best = max(scores, key=scores.get)
            pieces[name].append(by_sma[best][name].loc[f"{y}-01-01":f"{y}-12-31"])
            rows.append({"Year": y, "Strategy": name, "Chosen SMA": best})
    choices = pd.DataFrame(rows)
    stitched = {f"{name} (walk-forward)": pd.concat(p) for name, p in pieces.items()}
    a = f"{first_year}-01-01"
    fixed = {f"{name} (fixed 200 days)": by_sma[200][name].loc[a:] for name in pieces}
    table = pd.DataFrame({k: summary(v) for k, v in {**stitched, **fixed}.items()}).T
    return choices, table


def main():
    prices = load_prices(C.TICKERS, C.START, C.END)
    rf = load_riskfree(prices.index, C.START, C.END)
    start = prices.index[C.SMA_WINDOW + C.KELLY_LOOKBACK + 1]
    split = pd.Timestamp(C.SPLIT_DATE)
    bts = build_all(prices, rf)

    boot = bootstrap(bts, start, split)
    boot.to_csv(OUT / "bootstrap.csv", index=False, float_format="%.4f")

    choices, wf = walk_forward(prices, rf)
    choices.to_csv(OUT / "walkforward_choices.csv", index=False)
    wf.to_csv(OUT / "walkforward.csv", float_format="%.4f")

    names = TREND + [COMBO] + SPYX
    roll = rolling_windows(bts, names, start)
    roll.to_csv(OUT / "rolling_windows.csv", index=False, float_format="%.4f")
    piv = roll.pivot(index="Window", columns="Strategy", values="Sharpe")
    dd = roll.pivot(index="Window", columns="Strategy", values="Max Drawdown")
    wins = []
    for layer, base in [(TREND[1], TREND[0]), (TREND[2], TREND[0]), (TREND[3], TREND[0]), (COMBO, TREND[0]),
                        (SPYX[1], SPYX[0]), (SPYX[2], SPYX[0]), (SPYX[3], SPYX[0])]:
        wins.append({"Layer": layer, "Base": base, "Windows": len(piv),
                     "Higher Sharpe": int((piv[layer] > piv[base] + 1e-9).sum()),
                     "Smaller max drawdown": int((dd[layer] > dd[base] + 1e-9).sum())})
    wins = pd.DataFrame(wins)
    wins.to_csv(OUT / "rolling_wins.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("BOOTSTRAP (A minus B; 2,000 resamples, 63-day blocks)")
    print(boot.round(3).to_string(index=False))
    print("\nWALK-FORWARD (SMA chosen each year from the previous 5 years)")
    print(choices.pivot(index="Year", columns="Strategy", values="Chosen SMA").to_string())
    print(wf[["CAGR", "Volatility", "Sharpe", "Max Drawdown", "Calmar"]].round(3).to_string())
    print("\nROLLING 3-YEAR WINDOWS: how often the layer beats its base")
    print(wins.to_string(index=False))


if __name__ == "__main__":
    main()
