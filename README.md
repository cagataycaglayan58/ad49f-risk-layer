# Same Signal, Different Risk Layer

AD 49F Data and Decisions (Fall 2026) · Term Project · Group 10 (Risk Management Basics)
İbrahim Karot · Muhammed Emin Korkmaz · Çağatay Çağlayan

Report: [`report/AD49F_Group10_Report.pdf`](report/AD49F_Group10_Report.pdf) · Interactive dashboard: open `dashboard/` (see section 3) · Paper trading: `paper_trade.py`

Does risk management actually improve an investing strategy, or does it just make it smaller? We take **one simple trend signal** and run it with **four different risk layers**. All of them are compared against buy-and-hold benchmarks, net of trading costs, on an out-of-sample period that the parameters never saw.

> Academic exercise. Backtests and paper trading only. Not investment advice.

---

## 1. Strategy spec

### Hypothesis
A trend filter avoids part of large market declines. Our question is whether a risk layer on top of the signal improves **risk-adjusted** results, measured by Sharpe, Sortino, max drawdown and CVaR, or only cuts both risk and return by the same amount.

### Universe and data
| Item | Choice | Why |
|---|---|---|
| Assets | SPY (US equities), TLT (long Treasuries), GLD (gold) | Three assets that often move differently in crises |
| Prices | Adjusted close from yfinance (dividends included) | Total return, not just price change |
| Cash rate | 13-week T-bill yield (^IRX) | Uninvested cash earns a realistic rate; Sharpe uses excess returns |
| Period | 2005 → today; warm-up first ~450 days | GLD starts Nov 2004 |
| Split | In-sample before 2017-01-01, out-of-sample after | Parameters were fixed before looking at the out-of-sample period |

ETFs, not single stocks, so there is **no survivorship bias**: we do not pick today's winners in hindsight.

### Base signal (identical in every version)
For each asset, at the close of each day: if price > 200-day simple moving average, hold 1/3 of the portfolio in it. Otherwise that 1/3 sits in cash.

### Risk layers
Each layer computes **one exposure multiplier per day** from the base strategy's *past* returns. All base weights are multiplied by it. Total exposure is capped at 100% (no leverage).

| # | Layer | Rule |
|---|---|---|
| 1 | No risk control | Multiplier = 1 |
| 2 | Volatility targeting | Multiplier = 10% / realised vol (60-day), capped at 1 |
| 3 | Half-Kelly sizing | Multiplier = 0.5 × μ / σ² of trailing 252-day excess returns, clipped to [0, 1] |
| 4 | Drawdown de-risking | 50% exposure if the base strategy is 10% below its peak, 25% if 20% below |

### Benchmarks
SPY buy-and-hold, and an equal-weight 3-ETF portfolio rebalanced daily (rebalancing trades are charged).

### Experiment 2: the same layers on SPY buy-and-hold
Experiment 1 showed that the trend filter already keeps volatility near 7% and drawdowns near 12%, so the layers have little left to do. **After seeing those results** we added a second experiment: the same four layers on a volatile base (100% SPY). The question is when a risk layer actually adds value. Because this experiment was designed after looking at the data, we treat it as exploratory and say so in the report.

### Exploratory strategy 5: per-asset volatility targeting
Added after experiment 2. Each ETF's 1/3 sleeve is scaled by min(10% / its own 60-day volatility, 1) before the trend filter decides whether it is held. The idea combines the two findings: volatility targeting works on a volatile single asset, and the trend filter works on the mix.

### Success criteria
A layer counts as "better" if, **out-of-sample and net of costs**, it improves Sharpe or cuts max drawdown / CVaR clearly, **without** the result depending on one lucky parameter choice. The sensitivity table checks the parameter part.

---

## 2. Backtest hygiene (how we avoid fooling ourselves)

| Risk | What we do |
|---|---|
| Look-ahead bias | Weights decided at close *t* are held on day *t+1* (`backtest.py`). A test checks this. T-bill rate is lagged one day. |
| Overfitting | Parameters are round, standard values fixed in `config.py`. Out-of-sample period reported separately. Sensitivity analysis on every parameter. |
| Costs | 5 bps per unit of turnover by default; sensitivity at 0/5/10/20 bps. Cost drag reported per strategy. |
| Survivorship bias | Broad ETFs instead of hand-picked stocks |
| Wrong formulas | `tests/test_core.py` checks CAGR, Sharpe annualisation, max drawdown, timing and costs against hand-computed examples |

---

## 3. How to run

```bash
pip install -r requirements.txt
python -m pytest -q          # formula and timing checks
python run.py                # downloads data once (cached in data/), writes results/
python run.py --synthetic    # offline test on fake data (never used in the report)
python robustness.py         # bootstrap significance, walk-forward, rolling windows
python paper_trade.py        # daily paper trading: tomorrow's positions + log
python export_dashboard_data.py && cd dashboard && python -m http.server 8000
                             # then open http://localhost:8000 for the interactive lab
node dashboard/check_engine.js  # checks the dashboard's JavaScript engine against the Python results
```

Outputs in `results/`:
- `metrics_in_sample.csv`, `metrics_out_of_sample.csv`: the main comparison tables
- `metrics_full_period.csv`: same metrics over the whole period
- `crisis_returns.csv`: return of every strategy in 2008, 2011, COVID 2020 and 2022
- `calendar_returns.csv`: year-by-year returns
- `sensitivity.csv`: Sharpe / max drawdown / CAGR when each parameter changes
- `exp1_trend_layers.png`, `exp2_spy_layers.png`: growth, drawdown and exposure charts
- `run_output.txt`: console output of the last run
- `bootstrap.csv`: block-bootstrap 95% intervals for Sharpe and max-drawdown differences
- `walkforward.csv`, `walkforward_choices.csv`: yearly walk-forward choice of the moving-average window
- `rolling_windows.csv`, `rolling_wins.csv`: every 3-year window, and how often each layer beats its base
- `robustness_output.txt`: console output of robustness.py

`paper_trading/log.csv` holds the paper-trading record (date, strategy, return, equity, weights).

## 4. Main findings (data to 2026-12-11)
1. **The trend filter does most of the risk management.** Max drawdown falls from -55% (SPY) to about -12%. In the 2008 crisis the trend strategy gained +3% while SPY lost 55%.
2. **On top of trend, the layers add almost nothing.** Volatility targeting rarely binds, and the drawdown rule rarely triggers. The trend strategy's worst loss came in 2015, a slow, low-volatility whipsaw that a volatility-based layer cannot see.
3. **On SPY, volatility targeting is the one layer that works in both periods.** It halves max drawdown (-55% -> -23% in-sample, -34% -> -17% out-of-sample) while keeping Sharpe roughly the same or better.
4. **Half-Kelly is unstable.** It is worst in-sample and best out-of-sample on trend, and poor on SPY. The mean return in the Kelly formula is too noisy to estimate from one year of data.
5. **Costs matter.** The trend strategy trades about 9x its capital per year. At 20 bps its Sharpe drops from 0.60 to 0.41, below SPY with volatility targeting.
6. **Per-asset volatility targeting (exploratory) gives the smallest drawdowns.** Out-of-sample max drawdown -6.2% against -12.4% for plain trend, at a Sharpe of 0.61.
7. **No Sharpe difference is statistically significant; drawdown differences are.** In a 2,000-sample block bootstrap every Sharpe interval includes zero. The drawdown gains of SPY + volatility targeting, per-asset volatility targeting and trend versus SPY are significant, and both volatility-targeting variants have a smaller drawdown in all 18 rolling 3-year windows.
8. **Tuning the moving-average window every year does not help.** A walk-forward choice from the previous five years gives a Sharpe of 0.56 against 0.55 for the fixed 200 days (2012 onward).
9. **A volatility target changes size, not Sharpe.** Moving the target from 6% to 12% changes CAGR and drawdown a lot but Sharpe barely, as expected from a mostly linear scaling.

## 5. Repository layout

```
src/config.py     every parameter in one place
src/data.py       data pipeline (download, cache, align)
src/strategy.py   trend signal and benchmark weights
src/risk.py       the four risk layers
src/backtest.py   timing, cash, transaction costs
src/metrics.py    CAGR, vol, Sharpe, Sortino, max DD, VaR/CVaR, turnover
src/stats.py      block bootstrap and rolling windows
run.py            runs everything and writes results/
robustness.py     significance, walk-forward and rolling-window checks
paper_trade.py    daily paper trading (no orders are ever sent)
dashboard/        interactive lab: index.html, engine.js (JS port of the backtest), data.json
tests/            hand-checkable sanity tests
data/             cached prices (committed, so results are reproducible)
```

## 6. Known limitations
- Daily close-to-close execution; real fills would differ (slippage beyond the flat cost).
- A flat cost in bps ignores bid-ask changes in crises, when spreads widen.
- One 200-day signal and three ETFs; results may not generalise to other assets.
- yfinance adjusted prices can be revised by the provider over time.
- No leverage. A vol-targeting strategy with leverage would behave differently.
- Experiment 2 was added after seeing the results of experiment 1 (exploratory, not pre-registered).
- Strategy 5 was also designed after seeing results (exploratory).
- The bootstrap assumes the past distribution of returns, resampled in 63-day blocks, is representative of the future.
- With no leverage, the Kelly estimate is usually well above 1 or below 0. The half-Kelly layer therefore often behaves like an on/off switch on recent performance, not like fine-grained sizing. We discuss this in the report.
- Cost sensitivity of Sharpe is addressed in this report. In addition, when cost increases from 5 to 20 basis points, the trend strategy maximum drawdown increases from -12.6 percent to -17.2 percent during 2006-2026. Therefore, one of the primary advantages of the trend strategy relative to SPY is also dependent on cost.

## 7. Work log / roles
| Task | Who | Status |
|---|---|---|
| Strategy spec, repo structure, pipeline | Çağatay (with Claude Code) | Done |
| Robustness: bootstrap, walk-forward | Çağatay (with Claude Code) | Done |
| Paper trading module | Çağatay (with Claude Code) | Done |
| Interactive dashboard | Çağatay (with Claude Code) | Done |
| Risk layers and backtest engine | Çağatay (with Claude Code) | Done |
| Hand-check of Sharpe and max drawdown in Excel vs. tests | İbrahim | Done: matches to 4 decimals (see `verification/`) |
| Run on real data, sanity-check results | İbrahim | Done: 11/11 tests pass; `run.py` reproduces all result tables exactly |
| Report: results and discussion | Çağatay (with Claude Code) | Done (PDF in `report/`) |
| Report: limitations | Çağatay (with Claude Code) | Done |
| Presentation slides | Çağatay (with Claude Code) | Prepared; in-class presentation cancelled |
| Risk layer lab check; README limitation | Muhammed Emin (with Claude Code) | Done: vol target, cost and half-Kelly results match the report; new limitation on costs (section 6) |
