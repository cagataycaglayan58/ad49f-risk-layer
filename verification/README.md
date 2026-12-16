# Hand check of Sharpe and max drawdown (Excel vs code)

The syllabus asks us to check AI-written formulas against a small hand-computed example.
This folder does that for the two headline metrics in `src/metrics.py`.

## What was checked

- **Sample:** SPY adjusted close, 31 Jan 2020 to 31 Mar 2020 (41 daily returns), taken from
  `data/prices.csv`. Cash rate: previous day's ^IRX from `data/riskfree.csv`, as in `src/data.py`.
  We picked the COVID crash because it has a large, clear drawdown.
- **Excel** (`sharpe_drawdown_el_kontrolu.xlsx`, sheet `Hesap`): every step is a visible formula.
  - daily return = P_t / P_{t-1} - 1
  - daily risk-free = IRX / 100 / 252
  - excess return = daily return - daily risk-free
  - Sharpe = mean(excess) * 252 / (STDEV.S(excess) * sqrt(252))
  - equity = previous equity * (1 + return), starting at 1; drawdown = equity / running peak - 1;
    max drawdown = the minimum drawdown
- **Code** (`check_metrics.py`): runs `src.metrics.sharpe` and `src.metrics.max_drawdown` on the same rows.

## Result

| Metric | Excel | Code |
|---|---|---|
| Number of returns | 41 | 41 |
| Mean daily excess return | -0.004406 | -0.004406 |
| Daily std of excess return (sample) | 0.042258 | 0.042258 |
| Annualised Sharpe | -1.6551 | -1.6551 |
| Max drawdown | -33.72% | -33.72% |

Both match to the shown decimals. The peak is 19 Feb 2020 and the trough is 23 Mar 2020.

Points this confirms about the code:
1. Sharpe uses excess returns over T-bills, not raw returns.
2. Annualisation is mean × 252 over std × √252 (equivalently mean / std × √252), not mean × 252 / std.
3. The standard deviation is the sample one (pandas `.std()`, Excel `STDEV.S`), not the population one.
4. Drawdown is measured on compounded equity, starting from 1 before the first return,
   so a loss on day one counts.

## How to reproduce

```bash
source .venv/bin/activate
python verification/check_metrics.py
```

Open the Excel file and compare the `Sonuçlar` table (columns L and M; column N is the difference).

*Prepared by İbrahim Karaot with help from Claude Code. Claude built the Excel template and the script;
I went through each formula and compared the results.*
