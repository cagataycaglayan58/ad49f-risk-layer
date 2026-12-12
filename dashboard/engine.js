// Backtest engine for the dashboard: a line-by-line port of src/ (Python).
// Same timing rule, costs and metrics; tests/test_dashboard_engine.mjs checks
// that it reproduces the Python results.
"use strict";

const TD = 252;
const ASSETS = ["SPY", "TLT", "GLD"];

function pctChange(p) { // first value 0, like .pct_change().fillna(0)
  const r = new Float64Array(p.length);
  for (let i = 1; i < p.length; i++) r[i] = p[i] / p[i - 1] - 1;
  return r;
}

function rollingMean(x, w) { // NaN until a full window, like pandas .rolling(w).mean()
  const out = new Float64Array(x.length).fill(NaN);
  let s = 0, n = 0;
  for (let i = 0; i < x.length; i++) {
    if (Number.isNaN(x[i])) { s = 0; n = 0; continue; }
    s += x[i]; n++;
    if (n > w) { s -= x[i - w]; n = w; }
    if (n === w) out[i] = s / w;
  }
  return out;
}

function rollingStd(x, w) { // sample std (ddof=1); NaN until w valid values
  const out = new Float64Array(x.length).fill(NaN);
  for (let i = w - 1; i < x.length; i++) {
    let s = 0, ok = true;
    for (let j = i - w + 1; j <= i; j++) { if (Number.isNaN(x[j])) { ok = false; break; } s += x[j]; }
    if (!ok) continue;
    const m = s / w; let v = 0;
    for (let j = i - w + 1; j <= i; j++) v += (x[j] - m) ** 2;
    out[i] = Math.sqrt(v / (w - 1));
  }
  return out;
}

// ---- weights: arrays of [SPY, TLT, GLD] per day, decided at that day's close ----
function trendWeights(data, window) {
  const n = data.dates.length, w = [];
  const sma = ASSETS.map(a => rollingMean(data[a], window));
  for (let i = 0; i < n; i++) w.push(ASSETS.map((a, k) => (data[a][i] > sma[k][i] ? 1 / 3 : 0)));
  return w;
}
const constWeights = (n, row) => Array.from({ length: n }, () => row.slice());

function trendAssetVolWeights(data, window, target, lookback) {
  const on = trendWeights(data, window);
  const vols = ASSETS.map(a => {
    const r = new Float64Array(data[a].length).fill(NaN); // pct_change keeps NaN on day 0 here
    for (let i = 1; i < r.length; i++) r[i] = data[a][i] / data[a][i - 1] - 1;
    return rollingStd(r, lookback);
  });
  return on.map((row, i) => row.map((x, k) => {
    const v = vols[k][i] * Math.sqrt(TD);
    let s = Number.isNaN(v) ? 0 : Math.min(target / v, 1);
    if (!Number.isFinite(s)) s = 1;
    return x * s;
  }));
}

// ---- backtest: one-day lag, cash at T-bills, drift-aware turnover ----
function backtest(weights, rets, rf, costBps) {
  const n = rf.length, k = ASSETS.length;
  const net = new Float64Array(n), exposure = new Float64Array(n), turnover = new Float64Array(n);
  let prevDrift = new Array(k).fill(0);
  for (let t = 0; t < n; t++) {
    const pos = t === 0 ? new Array(k).fill(0) : weights[t - 1];
    let ex = 0, g = 0;
    for (let j = 0; j < k; j++) { ex += pos[j]; g += pos[j] * rets[j][t]; }
    g += (1 - ex) * rf[t];
    let to = 0;
    const drift = new Array(k);
    for (let j = 0; j < k; j++) {
      to += Math.abs(pos[j] - prevDrift[j]);
      drift[j] = pos[j] * (1 + rets[j][t]) / (1 + g);
    }
    prevDrift = drift;
    exposure[t] = ex; turnover[t] = to;
    net[t] = g - to * costBps / 1e4;
  }
  return { net, rf, exposure, turnover };
}

// ---- risk layers: one multiplier per day from the base strategy's own past ----
function scaleWeights(w, s) { return w.map((row, i) => row.map(x => x * s[i])); }

function volTargeting(w, baseBt, target, lookback, maxLev) {
  const sd = rollingStd(baseBt.net, lookback);
  const s = Array.from(sd, v => {
    if (Number.isNaN(v)) return 0;
    const q = target / (v * Math.sqrt(TD));
    return Number.isFinite(q) ? Math.min(q, maxLev) : maxLev;
  });
  return scaleWeights(w, s);
}

function fractionalKelly(w, baseBt, fraction, lookback, maxLev) {
  const ex = baseBt.net.map((r, i) => r - baseBt.rf[i]);
  const mu = rollingMean(ex, lookback), sd = rollingStd(ex, lookback);
  const s = Array.from(mu, (m, i) => {
    if (Number.isNaN(m)) return 0;
    const v = sd[i] ** 2;
    if (v === 0) return m > 0 ? maxLev : 0;
    return Math.min(Math.max(fraction * m / v, 0), maxLev);
  });
  return scaleWeights(w, s);
}

function drawdownDerisk(w, baseBt, firstCut) {
  const rules = [[firstCut, 0.5], [2 * firstCut, 0.25]];
  let eq = 1, peak = 1;
  const s = Array.from(baseBt.net, r => {
    eq *= 1 + r; peak = Math.max(peak, eq);
    const dd = eq / peak - 1;
    let m = 1;
    for (const [th, mult] of rules) if (dd <= th) m = mult;
    return m;
  });
  return scaleWeights(w, s);
}

// ---- metrics on a slice [a, b) of a backtest ----
function metrics(bt, a, b) {
  const r = bt.net.slice(a, b), rf = bt.rf.slice(a, b), n = r.length;
  const ex = r.map((x, i) => x - rf[i]);
  const mean = x => x.reduce((s, v) => s + v, 0) / x.length;
  const std = x => { const m = mean(x); return Math.sqrt(x.reduce((s, v) => s + (v - m) ** 2, 0) / (x.length - 1)); };
  let wealth = 1, peak = 1, mdd = 0;
  for (const x of r) { wealth *= 1 + x; peak = Math.max(peak, wealth); mdd = Math.min(mdd, wealth / peak - 1); }
  const cagr = wealth ** (TD / n) - 1;
  const down = Math.sqrt(mean(ex.map(x => Math.min(x, 0) ** 2))) * Math.sqrt(TD);
  const sorted = Array.from(r).sort((x, y) => x - y);
  const pos = 0.05 * (n - 1), lo = Math.floor(pos), q = sorted[lo] + (sorted[Math.min(lo + 1, n - 1)] - sorted[lo]) * (pos - lo);
  const tail = sorted.filter(x => x <= q);
  return {
    cagr, vol: std(r) * Math.sqrt(TD), sharpe: mean(ex) * TD / (std(ex) * Math.sqrt(TD)),
    sortino: mean(ex) * TD / down, mdd, calmar: mdd < 0 ? cagr / -mdd : NaN,
    var95: -q, cvar95: -mean(tail),
    exposure: mean(bt.exposure.slice(a, b)), turnover: mean(bt.turnover.slice(a, b)) * TD,
  };
}

// ---- everything the page needs for one set of parameters ----
function runAll(data, p) {
  const n = data.dates.length;
  const rets = ASSETS.map(a => pctChange(data[a]));
  const rf = Float64Array.from(data.rf, x => x / 1e6);
  const base = p.base === "spy" ? constWeights(n, [1, 0, 0]) : trendWeights(data, p.sma);
  const baseBt = backtest(base, rets, rf, 0);
  let w;
  switch (p.layer) {
    case "vol": w = volTargeting(base, baseBt, p.volTarget, 60, 1); break;
    case "kelly": w = fractionalKelly(base, baseBt, p.kelly, 252, 1); break;
    case "dd": w = drawdownDerisk(base, baseBt, p.ddCut); break;
    case "assetvol": w = p.base === "spy" ? volTargeting(base, baseBt, p.volTarget, 60, 1)
                                          : trendAssetVolWeights(data, p.sma, p.volTarget, 60); break;
    default: w = base;
  }
  return {
    strategy: backtest(w, rets, rf, p.cost),
    base: backtest(base, rets, rf, p.cost),
    spy: backtest(constWeights(n, [1, 0, 0]), rets, rf, p.cost),
    ew: backtest(constWeights(n, [1 / 3, 1 / 3, 1 / 3]), rets, rf, p.cost),
  };
}

if (typeof module !== "undefined") module.exports = { runAll, metrics, backtest, trendWeights, ASSETS };
