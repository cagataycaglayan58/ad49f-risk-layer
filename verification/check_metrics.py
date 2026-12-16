"""Run the project's own metric functions on the small sample used in the Excel check.

Sample: SPY, 2020-01-31 to 2020-03-31 (41 daily returns), the same rows as
verification/sharpe_drawdown_el_kontrolu.xlsx.
Run from the repo root:  python verification/check_metrics.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import max_drawdown, sharpe  # noqa: E402

prices = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True)["SPY"]
irx = pd.read_csv(ROOT / "data" / "riskfree.csv", index_col=0, parse_dates=True).iloc[:, 0]

# Same rule as src/data.py: yesterday's quote, percent per year -> daily
rf_all = (irx / 100).reindex(prices.index).ffill().shift(1) / 252

sample = prices.loc["2020-01-31":"2020-03-31"]
r = sample.pct_change().dropna()
excess = r - rf_all.loc[r.index]

print(f"Gün sayısı (getiri)     : {len(r)}")
print(f"Ortalama günlük excess  : {excess.mean():.6f}")
print(f"Günlük std (excess)     : {excess.std():.6f}")
print(f"Yıllık Sharpe           : {sharpe(excess):.4f}")
print(f"Max drawdown            : {max_drawdown(r):.4f}")
