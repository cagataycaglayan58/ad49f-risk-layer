"""Paper trading: run once a day after the US close to get tomorrow's positions.

    python paper_trade.py                      # downloads fresh prices, updates the log
    python paper_trade.py --as-of 2026-11-30   # replay a past day from cached data (testing)

What it does, every run:
1. Refreshes prices and the T-bill rate (or uses the cache with --as-of).
2. Marks yesterday's paper positions to market: the return they earned today.
3. Computes the target weights for the next session for each tracked strategy.
4. Appends both to paper_trading/log.csv and prints a short report.

No orders are sent anywhere. Simulated trading only, as the course requires.
Schedule it with cron (Mac/Linux), e.g. 23:30 Istanbul time on weekdays:
    30 23 * * 1-5 cd ~/Desktop/AD49F && .venv/bin/python paper_trade.py >> paper_trading/cron.log 2>&1
"""
import argparse
from pathlib import Path

import pandas as pd

from src import config as C
from src.backtest import strategy_returns
from src.data import load_prices, load_riskfree
from src.risk import vol_targeting
from src.strategy import buy_and_hold_weights, trend_asset_vol_weights

LOG = Path(__file__).resolve().parent / "paper_trading" / "log.csv"


def target_weights(prices, rf):
    """Target weights (decided at today's close) for the strategies we track live."""
    rets = prices.pct_change().fillna(0.0)
    spy = buy_and_hold_weights(prices, "SPY")
    spy_bt = strategy_returns(spy, rets, 0.0, rf)
    return {
        "SPY + volatility targeting": vol_targeting(spy, spy_bt, C.VOL_TARGET, C.VOL_LOOKBACK,
                                                     C.MAX_LEVERAGE, C.TRADING_DAYS),
        "Trend + per-asset vol targeting": trend_asset_vol_weights(prices, C.SMA_WINDOW, C.VOL_TARGET,
                                                                    C.VOL_LOOKBACK, C.TRADING_DAYS),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--as-of", help="replay this date from the cache (YYYY-MM-DD)")
    args = p.parse_args()

    prices = load_prices(C.TICKERS, C.START, C.END, refresh=args.as_of is None)
    rf = load_riskfree(prices.index, C.START, C.END, refresh=args.as_of is None)
    if args.as_of:
        prices = prices.loc[:args.as_of]
        rf = rf.loc[:args.as_of]
    today = prices.index[-1]
    rets = prices.pct_change().fillna(0.0)

    log = pd.read_csv(LOG, parse_dates=["date"]) if LOG.exists() else pd.DataFrame()
    if not log.empty and (log["date"] == today).any():
        print(f"{today.date()} is already in the log; nothing to do.")
        return

    rows = []
    for name, w in target_weights(prices, rf).items():
        target = w.iloc[-1]
        prev = log[log["strategy"] == name].tail(1) if not log.empty else pd.DataFrame()
        if prev.empty:
            pnl, equity = 0.0, 1.0
            held = pd.Series(0.0, index=C.TICKERS)
        else:
            held = prev[[f"w_{t}" for t in C.TICKERS]].iloc[0]
            held.index = C.TICKERS
            gross = float((held * rets.iloc[-1]).sum() + (1 - held.sum()) * rf.iloc[-1])
            trade = float((target - held).abs().sum())
            pnl = gross - trade * C.COST_BPS / 1e4
            equity = float(prev["equity"].iloc[0]) * (1 + pnl)
        rows.append({"date": today.date(), "strategy": name, "return_today": round(pnl, 6),
                     "equity": round(equity, 6), "exposure": round(float(target.sum()), 4),
                     **{f"w_{t}": round(float(target[t]), 4) for t in C.TICKERS}})

    new = pd.DataFrame(rows)
    LOG.parent.mkdir(exist_ok=True)
    new.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)

    print(f"Paper trading report for {today.date()} (positions for the next session)")
    for r in rows:
        w = ", ".join(f"{t} {r[f'w_{t}']:.0%}" for t in C.TICKERS)
        cash = 1 - r["exposure"]
        print(f"  {r['strategy']}: {w}, T-bills {cash:.0%} | today {r['return_today']:+.2%} | equity {r['equity']:.4f}")


if __name__ == "__main__":
    main()
