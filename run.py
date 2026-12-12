"""Run the full experiment: same signal, different risk layers.

    python run.py              # real data via yfinance (cached in data/)
    python run.py --refresh    # re-download prices and T-bill rates
    python run.py --synthetic  # fake data, only to test that the code runs

Outputs (results/):
    metrics_in_sample.csv, metrics_out_of_sample.csv   main comparison tables
    sensitivity.csv                                    robustness to parameter choices
    equity_and_drawdown.png, exposure.png              charts for the report
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from src import config as C
from src.backtest import strategy_returns
from src.data import load_prices, load_riskfree, synthetic_prices, synthetic_riskfree
from src.metrics import summary
from src.risk import drawdown_derisk, fractional_kelly, no_control, vol_targeting
from src.strategy import buy_and_hold_weights, equal_weight, trend_asset_vol_weights, trend_weights

OUT = Path(__file__).resolve().parent / "results"
BENCH = ["Benchmark: SPY buy-and-hold", "Benchmark: Equal-weight 3 ETF"]


def layers(base_w, base_bt, names, vol_target, kelly_fraction, dd_rules):
    """Apply the same four risk treatments to any base portfolio."""
    return {
        names[0]: no_control(base_w, base_bt),
        names[1]: vol_targeting(base_w, base_bt, vol_target, C.VOL_LOOKBACK, C.MAX_LEVERAGE, C.TRADING_DAYS),
        names[2]: fractional_kelly(base_w, base_bt, kelly_fraction, C.KELLY_LOOKBACK, C.MAX_LEVERAGE),
        names[3]: drawdown_derisk(base_w, base_bt, dd_rules),
    }


TREND = ["1. Trend, no risk control", "2. Trend + volatility targeting",
         "3. Trend + half-Kelly sizing", "4. Trend + drawdown de-risking"]
COMBO = "5. Trend + per-asset vol targeting"
SPYX = ["A. SPY, no risk control", "B. SPY + volatility targeting",
        "C. SPY + half-Kelly sizing", "D. SPY + drawdown de-risking"]


def build_all(prices, rf, sma=C.SMA_WINDOW, cost_bps=C.COST_BPS, vol_target=C.VOL_TARGET,
              kelly_fraction=C.KELLY_FRACTION, dd_rules=C.DD_RULES, include_spy=True):
    rets = prices.pct_change().fillna(0.0)
    weights = {BENCH[0]: buy_and_hold_weights(prices, "SPY"), BENCH[1]: equal_weight(prices)}

    # Experiment 1: risk layers on the trend strategy (the main design)
    trend = trend_weights(prices, sma)
    trend_bt = strategy_returns(trend, rets, cost_bps=0.0, rf=rf)  # what the risk layers observe
    weights.update(layers(trend, trend_bt, TREND, vol_target, kelly_fraction, dd_rules))
    # Exploratory, added after experiment 2: volatility targeting inside each asset's sleeve
    weights[COMBO] = trend_asset_vol_weights(prices, sma, vol_target, C.VOL_LOOKBACK, C.TRADING_DAYS)

    # Experiment 2 (added after seeing experiment 1): the same layers on a volatile base, SPY
    if include_spy:
        spy = buy_and_hold_weights(prices, "SPY")
        spy_bt = strategy_returns(spy, rets, cost_bps=0.0, rf=rf)
        weights.update(layers(spy, spy_bt, SPYX, vol_target, kelly_fraction, dd_rules))

    return {name: strategy_returns(w, rets, cost_bps, rf) for name, w in weights.items()}


CRISES = {
    "2008 crisis (Oct 07 - Mar 09)": ("2007-10-09", "2009-03-09"),
    "Euro crisis (Apr 11 - Oct 11)": ("2011-04-29", "2011-10-03"),
    "COVID crash (Feb 20 - Mar 20)": ("2020-02-19", "2020-03-23"),
    "2022 stocks+bonds (Jan - Oct 22)": ("2022-01-03", "2022-10-12"),
}


def table(bts, start, end=None):
    return pd.DataFrame({name: summary(bt.loc[start:end]) for name, bt in bts.items()}).T


def crisis_table(bts):
    """Total return in each named crisis (SPY peak to trough)."""
    out = {}
    for label, (a, b) in CRISES.items():
        out[label] = {name: (1 + bt.loc[a:b, "net"]).prod() - 1 for name, bt in bts.items()}
    return pd.DataFrame(out)


def calendar_returns(bts, start):
    return pd.DataFrame({name: bt.loc[start:, "net"].groupby(bt.loc[start:].index.year)
                         .apply(lambda r: (1 + r).prod() - 1) for name, bt in bts.items()})


def sensitivity(prices, rf, start):
    """Change one parameter at a time; a robust result should not flip."""
    runs = []
    grid = (
        [("SMA window", v, dict(sma=v)) for v in (100, 150, 200, 250)]
        + [("Cost (bps)", v, dict(cost_bps=v)) for v in (0, 5, 10, 20)]
        + [("Vol target", v, dict(vol_target=v)) for v in (0.06, 0.08, 0.10, 0.12)]
        + [("Kelly fraction", v, dict(kelly_fraction=v)) for v in (0.25, 0.5, 1.0)]
        + [("DD first cut", v, dict(dd_rules=[(v, 0.5), (2 * v, 0.25)])) for v in (-0.05, -0.10, -0.15)]
    )
    for param, value, kw in grid:
        bts = build_all(prices, rf, **kw)
        for name, bt in bts.items():
            if name in BENCH:
                continue
            s = summary(bt.loc[start:])
            runs.append({"Parameter": param, "Value": value, "Strategy": name, "Sharpe": s["Sharpe"],
                         "Max Drawdown": s["Max Drawdown"], "CAGR": s["CAGR"]})
    return pd.DataFrame(runs)


def plot_group(bts, names, start, split, title, fname):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 2, 1.3]})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, name in enumerate(names):
        bt = bts[name]
        c = colors[i % len(colors)]
        r = bt.loc[start:, "net"]
        eq = (1 + r).cumprod()
        style = "--" if name in BENCH else "-"
        ax1.plot(eq, style, label=name, lw=1.3, color=c)
        ax2.plot(eq / eq.cummax() - 1, style, lw=1.0, color=c)
        if name not in BENCH:
            ax3.plot(bt.loc[start:, "exposure"], lw=0.8, color=c)
    for ax in (ax1, ax2, ax3):
        ax.axvline(split, color="grey", lw=1, ls=":")
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:g}"))
    ax1.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax1.set_title(f"{title}: growth of $1, net of costs (log). Dotted line = out-of-sample start")
    ax1.legend(fontsize=8, loc="upper left")
    ax2.set_title("Drawdown")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax3.set_title("Invested exposure (rest earns T-bills)")
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    if args.synthetic:
        prices = synthetic_prices(C.TICKERS)
        rf = synthetic_riskfree(prices.index)
        split = prices.index[len(prices) * 2 // 3]
    else:
        prices = load_prices(C.TICKERS, C.START, C.END, refresh=args.refresh)
        rf = load_riskfree(prices.index, C.START, C.END, refresh=args.refresh)
        split = pd.Timestamp(C.SPLIT_DATE)

    # Warm-up: the 200-day SMA and the 252-day Kelly window need history first.
    start = prices.index[C.SMA_WINDOW + C.KELLY_LOOKBACK + 1]
    bts = build_all(prices, rf)

    OUT.mkdir(exist_ok=True)
    ins = table(bts, start, split - pd.Timedelta(days=1))
    oos = table(bts, split)
    full = table(bts, start)
    ins.to_csv(OUT / "metrics_in_sample.csv", float_format="%.4f")
    oos.to_csv(OUT / "metrics_out_of_sample.csv", float_format="%.4f")
    full.to_csv(OUT / "metrics_full_period.csv", float_format="%.4f")
    crisis_table(bts).to_csv(OUT / "crisis_returns.csv", float_format="%.4f")
    calendar_returns(bts, start).to_csv(OUT / "calendar_returns.csv", float_format="%.4f")
    sens = sensitivity(prices, rf, start)
    sens.to_csv(OUT / "sensitivity.csv", index=False, float_format="%.4f")
    plot_group(bts, BENCH + TREND + [COMBO], start, split, "Experiment 1, risk layers on the trend strategy",
               "exp1_trend_layers.png")
    plot_group(bts, [BENCH[1]] + SPYX, start, split, "Experiment 2, risk layers on SPY buy-and-hold",
               "exp2_spy_layers.png")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    cols = ["CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "CVaR 95% (1d)",
            "Avg Exposure", "Annual Turnover", "Annual Cost Drag"]
    for label, t, a, b in [("IN-SAMPLE", ins, start, split - pd.Timedelta(days=1)),
                           ("OUT-OF-SAMPLE", oos, split, prices.index[-1])]:
        print(f"\n{label}  {a.date()} -> {b.date()}")
        print(t[cols].round(3).to_string())
    print("\nCRISIS RETURNS")
    print(crisis_table(bts).round(3).to_string())
    print("\nSENSITIVITY (Sharpe, full period)")
    print(sens.pivot_table(index=["Parameter", "Value"], columns="Strategy", values="Sharpe").round(2).to_string())
    print(f"\nSaved tables and charts to {OUT}/")


if __name__ == "__main__":
    main()
