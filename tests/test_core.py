"""Sanity checks against small hand-computed examples.

The syllabus asks us to verify AI-written formulas. Each test below uses numbers
small enough to check by hand or in Excel.
Run with:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.backtest import strategy_returns
from src.metrics import cagr, max_drawdown, sharpe, sortino


def test_cagr_compounds_not_averages():
    # +10% then -10%: wealth = 1.1 * 0.9 = 0.99, so the result must be a LOSS
    r = pd.Series([0.10, -0.10])
    assert (1 + r).prod() == pytest.approx(0.99)
    assert cagr(r) < 0


def test_sharpe_annualisation():
    # mean = 0.001, std (sample) = 0.01  ->  Sharpe = 0.001*252 / (0.01*sqrt(252)) = 0.1*sqrt(252)
    r = pd.Series([0.011, -0.009] * 50)
    expected = r.mean() * 252 / (r.std() * np.sqrt(252))
    assert sharpe(r) == pytest.approx(expected)
    assert sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))


def test_sortino_ignores_upside():
    up_only = pd.Series([0.01, 0.02, 0.0])
    assert np.isnan(sortino(up_only))  # no downside -> undefined


def test_max_drawdown_by_hand():
    # equity: 1 -> 1.2 -> 0.9 -> 1.0 ; peak 1.2, trough 0.9 -> -25%
    r = pd.Series([0.2, 0.9 / 1.2 - 1, 1.0 / 0.9 - 1])
    assert max_drawdown(r) == pytest.approx(-0.25)


def test_max_drawdown_counts_loss_on_first_day():
    assert max_drawdown(pd.Series([-0.1, 0.0])) == pytest.approx(-0.1)


def test_no_look_ahead():
    # Weight switches to 100% at the close of day 1. Only day 2's return may count.
    idx = pd.RangeIndex(4)
    asset = pd.DataFrame({"A": [0.0, 0.05, 0.03, -0.02]}, index=idx)
    w = pd.DataFrame({"A": [0.0, 1.0, 1.0, 1.0]}, index=idx)
    bt = strategy_returns(w, asset, cost_bps=0)
    assert list(bt["gross"]) == pytest.approx([0.0, 0.0, 0.03, -0.02])


def test_costs_charged_on_turnover():
    idx = pd.RangeIndex(3)
    asset = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=idx)  # buy, then sell
    bt = strategy_returns(w, asset, cost_bps=10)
    # day 1: buy 100% -> 10bp ; day 2: sell 100% -> 10bp
    assert list(bt["cost"]) == pytest.approx([0.0, 0.001, 0.001])


def test_rebalancing_after_drift_is_charged():
    # 50/50 portfolio; A rises 10%, B flat. End of day: A = 0.55/1.05, B = 0.5/1.05.
    # Going back to 50/50 trades |0.5 - 0.5238| + |0.5 - 0.4762| = 0.0476
    idx = pd.RangeIndex(3)
    asset = pd.DataFrame({"A": [0.0, 0.10, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.5] * 3, "B": [0.5] * 3}, index=idx)
    bt = strategy_returns(w, asset, cost_bps=0)
    assert bt["turnover"].iloc[1] == pytest.approx(1.0)        # initial purchase
    assert bt["turnover"].iloc[2] == pytest.approx(0.05 / 1.05)


def test_buy_and_hold_single_asset_has_no_turnover_after_entry():
    idx = pd.RangeIndex(4)
    asset = pd.DataFrame({"A": [0.0, 0.05, -0.03, 0.02]}, index=idx)
    w = pd.DataFrame({"A": [1.0] * 4}, index=idx)
    bt = strategy_returns(w, asset, cost_bps=0)
    assert list(bt["turnover"].iloc[2:]) == pytest.approx([0.0, 0.0])


def test_block_bootstrap_identical_strategies_give_zero():
    from src.stats import compare
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    bt = pd.DataFrame({"net": rng.normal(0.0005, 0.01, 300), "rf": 0.0}, index=idx)
    out = compare(bt, bt, n_reps=200)
    assert out["dSharpe"] == pytest.approx(0.0)
    assert out["dSharpe 2.5%"] == pytest.approx(0.0) and out["dSharpe 97.5%"] == pytest.approx(0.0)


def test_block_indices_are_consecutive_within_blocks():
    from src.stats import block_indices
    idx = block_indices(100, 5, 10, np.random.default_rng(0))
    assert idx.shape == (5, 100)
    steps = np.diff(idx[:, :10], axis=1) % 100
    assert (steps == 1).all()
