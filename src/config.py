"""Project-wide settings. Change parameters here, not inside the code."""

TICKERS = ["SPY", "TLT", "GLD"]      # US equities, long Treasuries, gold
START = "2005-01-01"                 # GLD starts Nov 2004
END = None                           # None = up to today
SPLIT_DATE = "2017-01-01"            # in-sample before, out-of-sample from here on

TRADING_DAYS = 252
COST_BPS = 5.0                       # one-way cost per unit of turnover, in basis points

# Signal
SMA_WINDOW = 200                     # trend filter: hold an asset only if price > 200-day SMA

# Risk layers
VOL_TARGET = 0.10                    # 10% annualised volatility target
VOL_LOOKBACK = 60                    # days used to estimate realised volatility
KELLY_FRACTION = 0.5                 # half-Kelly
KELLY_LOOKBACK = 252                 # days used to estimate mean and variance
MAX_LEVERAGE = 1.0                   # no leverage: total exposure capped at 100%
DD_RULES = [(-0.10, 0.5), (-0.20, 0.25)]  # (drawdown threshold, exposure multiplier)
