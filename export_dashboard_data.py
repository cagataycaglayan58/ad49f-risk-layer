"""Write dashboard/data.json from the cached prices (run after run.py --refresh)."""
import json
from pathlib import Path

from src import config as C
from src.data import load_prices, load_riskfree

prices = load_prices(C.TICKERS, C.START, C.END)
rf = load_riskfree(prices.index, C.START, C.END)
data = {"dates": [d.strftime("%Y-%m-%d") for d in prices.index],
        **{t: [round(v, 4) for v in prices[t]] for t in C.TICKERS},
        "rf": [round(v * 1e6, 4) for v in rf]}  # daily T-bill rate in millionths
out = Path(__file__).resolve().parent / "dashboard" / "data.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print(f"wrote {out} ({len(data['dates'])} days)")
