"""Fills, costs and the start day in BacktestEngine.run, on a made-up market."""

import numpy as np
import pandas as pd
import pytest

import app
from conftest import FixedClassifier, FixedOptimizer, one_asset, run_engine

COST = 0.001      # 10 basis points per unit of turnover


def test_value_on_the_day_a_portfolio_is_chosen_does_not_depend_on_the_choice(market):
    """
    The look-ahead test. Whatever is bought at the first close, the account is
    worth the same that evening: the starting money minus the cost of buying.
    With the first published fills the choice already earned that day's return.
    """
    assets = market.all_tickers
    day_one = {}
    for ticker in ("SMH", "TLT"):
        for execution in ("next_bar", "same_bar"):
            results, _ = run_engine(market, FixedOptimizer(assets, [one_asset(assets, ticker)]),
                                    FixedClassifier(), execution=execution)
            day_one[ticker, execution] = results["Portfolio"].iloc[0]
            first_day = results.index[0]
    assert day_one["SMH", "next_bar"] == pytest.approx(100000 * (1 - COST))
    assert day_one["TLT", "next_bar"] == day_one["SMH", "next_bar"]
    for ticker in ("SMH", "TLT"):
        earned = market.returns.loc[first_day, ticker]
        assert abs(earned) > 1e-4
        assert day_one[ticker, "same_bar"] == pytest.approx(100000 * (1 - COST) * (1 + earned))
    assert day_one["SMH", "same_bar"] != day_one["TLT", "same_bar"]


def test_next_bar_curve_is_the_holdings_carried_by_prices(market):
    """Rebuild the curve from prices alone, segment by segment, and compare."""
    assets = market.all_tickers
    cycle = 30
    baskets = [0.5 * one_asset(assets, "QQQ") + 0.5 * one_asset(assets, "TLT"),
               0.2 * one_asset(assets, "QQQ") + 0.8 * one_asset(assets, "GLD"),
               one_asset(assets, "SMH")]
    # each basket is asked for twice in a row: the second time the only trade is
    # the one that undoes the drift, so the cost depends on what is actually held
    weight_list = [baskets[(k // 2) % 3] for k in range(200)]
    results, engine = run_engine(market, FixedOptimizer(assets, weight_list), FixedClassifier(cycle))
    prices = market.prices[assets].loc[results.index]
    value, expected = 100000.0, []
    held = np.zeros(len(assets))                      # weights right after the last trade
    last_trade = None
    for k, date in enumerate(results.index):
        if last_trade is not None:
            growth = (prices.loc[date] / prices.loc[last_trade]).values
            value = value_after_trade * float(held @ growth)
            drifted = held * growth / float(held @ growth)
        else:
            drifted = held
        if k % cycle == 0:
            target = weight_list[k // cycle]
            value -= value * np.abs(target - drifted).sum() * COST
            held, last_trade, value_after_trade = target, date, value
        expected.append(value)
    np.testing.assert_allclose(results["Portfolio"].values, expected, rtol=1e-10)
    assert len(engine.weights_history) == len(results) // cycle + (len(results) % cycle > 0)
    assert engine.final_holdings.sum() == pytest.approx(results["Portfolio"].iloc[-1])
    # the benchmark is SPY bought at the first close
    spy = prices["SPY"] / prices["SPY"].iloc[0] * 100000
    np.testing.assert_allclose(results["Benchmark"].values, spy.values, rtol=1e-10)


def test_engine_reads_nothing_dated_after_the_decision(market):
    """Record what run() hands to the optimiser and to the regime rule at every rebalance."""
    assets = market.all_tickers
    seen, rules = [], []

    class Recorder(FixedOptimizer):
        def optimize(self, lookback, momentum, ir, vols, regime, above, prob):
            seen.append((lookback.index[0], lookback.index[-1], len(lookback), momentum.name,
                         ir.name, vols.name, above.name, prob))
            return super().optimize()

    class Rule(FixedClassifier):
        def get_regime(self, prob, spy_above, vol, tlt, premium):
            rules.append((prob, spy_above, vol, tlt, premium))
            return "RISK_ON"

    results, engine = run_engine(market, Recorder(assets, [one_asset(assets, "QQQ")]), Rule(30))
    days = list(results.index)
    all_days = list(market.get_aligned_data()[0].index)
    assert len(seen) == len(rules) == len(engine.weights_history) > 20
    for (first, last, rows, *labels, prob), rule, row in zip(seen, rules, engine.weights_history):
        day = row["date"]
        position = all_days.index(day)
        # the return window is the 252 days that end the day BEFORE the decision
        assert last == all_days[position - 1] and first == all_days[position - 252] and rows == 252
        # momentum, information ratio, volatility and the trend flags are the decision day's own
        assert all(label == day for label in labels)
        assert prob == rule[0] == 0.6
        assert rule[1] == market.above_sma.loc[day, "SPY"]
        assert rule[2:] == tuple(market.features.loc[day, ["realized_vol", "tlt_momentum",
                                                           "equity_risk_premium"]])
    assert days[0] == engine.weights_history[0]["date"]


def test_same_bar_keeps_the_first_published_arithmetic(market):
    """Kept so the old figures can be reproduced: new weights earn the day they were chosen."""
    assets = market.all_tickers
    cycle = 30
    weight_list = [one_asset(assets, "QQQ"), one_asset(assets, "TLT")] * 100
    results, _ = run_engine(market, FixedOptimizer(assets, weight_list), FixedClassifier(cycle),
                            execution="same_bar")
    returns = market.returns[assets].loc[results.index]
    value, weights, expected, benchmark = 100000.0, np.zeros(len(assets)), [], []
    bench = 100000.0
    for k, date in enumerate(results.index):
        if k % cycle == 0:
            target = weight_list[k // cycle]
            value -= value * np.abs(target - weights).sum() * COST
            weights = target
        value *= 1 + float(weights @ returns.loc[date].values)
        bench *= 1 + returns.loc[date, "SPY"]
        expected.append(value)
        benchmark.append(bench)
    np.testing.assert_allclose(results["Portfolio"].values, expected, rtol=1e-10)
    np.testing.assert_allclose(results["Benchmark"].values, benchmark, rtol=1e-10)


def test_fills_change_the_result_only_through_timing(market):
    """Same decisions, same days: the two fill rules differ, and next-bar is not a relabelling."""
    assets = market.all_tickers
    weight_list = [one_asset(assets, "SMH"), one_asset(assets, "SHY")] * 100
    late, _ = run_engine(market, FixedOptimizer(assets, weight_list), FixedClassifier(21))
    early, _ = run_engine(market, FixedOptimizer(assets, weight_list), FixedClassifier(21),
                          execution="same_bar")
    assert list(late.index) == list(early.index)
    assert not np.allclose(late["Portfolio"], early["Portfolio"], rtol=1e-3)


def test_start_offset_moves_the_first_rebalance(market):
    assets = market.all_tickers
    optimizer = lambda: FixedOptimizer(assets, [one_asset(assets, "QQQ")])
    base, base_engine = run_engine(market, optimizer(), FixedClassifier())
    later, later_engine = run_engine(market, optimizer(), FixedClassifier(), start_offset=5)
    assert later.index[0] == base.index[5] and later.index[-1] == base.index[-1]
    assert later_engine.weights_history[0]["date"] == base.index[5]
    assert base_engine.weights_history[1]["date"] == base.index[42]
    assert later_engine.weights_history[1]["date"] == base.index[47]
    with pytest.raises(ValueError):
        run_engine(market, optimizer(), FixedClassifier(), start_offset=-1)
    with pytest.raises(ValueError):
        run_engine(market, optimizer(), FixedClassifier(), execution="tomorrow")


def test_default_is_next_bar():
    import inspect
    signature = inspect.signature(app.BacktestEngine.run)
    assert signature.parameters["execution"].default == "next_bar"
    assert signature.parameters["start_offset"].default == 0
    training = inspect.signature(app.AdaptiveRegimeClassifier.walk_forward_train)
    assert training.parameters["purge"].default is True


def test_backtest_runs_on_read_only_price_arrays(market):
    """
    pandas 3 hands out read-only arrays. The first version changed one in
    place and stopped on the first day of the backtest with "assignment
    destination is read-only".
    """
    assets = market.all_tickers
    try:
        context = pd.option_context("mode.copy_on_write", True)
    except Exception:                       # the option is gone once it is always on
        context = None
    def run():
        return run_engine(market, FixedOptimizer(assets, [one_asset(assets, "QQQ")]), FixedClassifier())[0]
    if context is None:
        results = run()
    else:
        with context:
            results = run()
    assert len(results) > 1000 and results["Portfolio"].iloc[-1] > 0


def test_missing_returns_count_as_zero_and_nothing_is_changed_in_place():
    import inspect
    import re
    source = inspect.getsource(app.BacktestEngine.run)
    assert "np.nan_to_num(daily_ret, nan=0.0)" in source
    # no positional second argument anywhere in the app: that argument is `copy`
    whole = inspect.getsource(app)
    assert not re.search(r"nan_to_num\([^)]*,\s*[0-9]", whole)
