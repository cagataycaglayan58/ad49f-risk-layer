// Checks the dashboard engine against the Python results: run from dashboard/ with  node check_engine.js
// and compare the printed out-of-sample figures with results/metrics_out_of_sample.csv
const E = require(require('path').join(__dirname,'engine.js'));
const data = JSON.parse(require('fs').readFileSync(require('path').join(__dirname,'data.json')));
const idx = d => data.dates.findIndex(x => x >= d);
const start = 453, split = idx('2017-01-01'), end = data.dates.length;
const P = {sma:200, volTarget:0.10, kelly:0.5, ddCut:-0.10, cost:5};
const cases = [['trend','none'],['trend','vol'],['trend','kelly'],['trend','dd'],['trend','assetvol'],['spy','vol'],['spy','kelly'],['spy','dd']];
for (const [base, layer] of cases) {
  const r = E.runAll(data, {...P, base, layer});
  const m = E.metrics(r.strategy, split, end);
  console.log(base, layer, 'OOS sharpe', m.sharpe.toFixed(3), 'mdd', m.mdd.toFixed(3), 'cagr', m.cagr.toFixed(3), 'to', m.turnover.toFixed(2));
}
const r = E.runAll(data, {...P, base:'trend', layer:'none'});
const e = E.metrics(r.ew, start, split); console.log('EW IS sharpe', e.sharpe.toFixed(3), 'to', e.turnover.toFixed(3));
