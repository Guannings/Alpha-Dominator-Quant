"""evaluate.py: its measures, its simple alternatives, and one small end-to-end run."""

import json

import numpy as np
import pandas as pd
import pytest

import evaluate


def test_curve_stats_on_a_curve_with_known_answers():
    days = pd.bdate_range("2020-01-01", periods=253)
    doubling = pd.Series(np.exp(np.linspace(0, np.log(2), 253)), index=days)
    stats = evaluate.curve_stats(doubling)
    assert stats["days"] == 252
    assert stats["cagr"] == pytest.approx(1.0)
    assert stats["total_return"] == pytest.approx(1.0)
    assert stats["max_drawdown"] == 0
    assert stats["vol"] == pytest.approx(0, abs=1e-12)
    # scale does not matter, and a fall from 1.2 to 0.9 is a 25% drawdown
    bumpy = pd.Series([50.0, 60.0, 45.0, 75.0], index=days[:4])
    assert evaluate.curve_stats(bumpy)["max_drawdown"] == pytest.approx(-0.25)
    assert evaluate.curve_stats(bumpy)["total_return"] == pytest.approx(0.5)
    # volatility is the daily standard deviation times the root of 252
    walk = pd.Series(np.cumprod(1 + np.tile([0.01, -0.005], 126)), index=days[:252])
    stats = evaluate.curve_stats(walk)
    daily = np.tile([0.01, -0.005], 126)[1:]
    assert stats["vol"] == pytest.approx(np.std(daily, ddof=1) * np.sqrt(252))
    # Sharpe is (CAGR - 4%) / volatility, as app.py defines it
    assert stats["sharpe"] == pytest.approx((stats["cagr"] - 0.04) / stats["vol"])
    half_year = pd.Series(np.exp(np.linspace(0, np.log(1.1), 127)), index=days[:127])
    assert evaluate.curve_stats(half_year)["cagr"] == pytest.approx(1.1 ** 2 - 1)


def test_since_starts_at_the_last_close_before_the_date():
    days = pd.bdate_range("2026-02-02", periods=10)            # Mon 2 Feb to Fri 13 Feb
    curve = pd.Series(np.arange(1.0, 11.0), index=days)
    part = evaluate.since(curve, "2026-02-07")                 # a Saturday
    assert part.index[0] == pd.Timestamp("2026-02-06") and part.iloc[0] == 5.0
    assert len(part) == 6
    assert evaluate.curve_stats(part)["total_return"] == pytest.approx(1.0)


def test_one_fund_basket_is_buy_and_hold(market):
    dates = market.prices.index[300:900]
    basket = evaluate.fixed_basket(market.returns, {"QQQ": 1.0}, dates)
    held = evaluate.buy_and_hold(market.prices, "QQQ", dates)
    np.testing.assert_allclose(basket.values, held.values, rtol=1e-10)


def test_basket_drifts_then_pays_to_be_brought_back(market):
    dates = market.prices.index[300:900]
    paid = evaluate.fixed_basket(market.returns, {"QQQ": 1.0, "TLT": 1.0}, dates, cost=0.001)
    growth = market.prices[["QQQ", "TLT"]].loc[dates] / market.prices[["QQQ", "TLT"]].loc[dates[0]]
    # until the first rebalance: half in each fund, carried by prices
    np.testing.assert_allclose(paid.iloc[:42].values, growth.iloc[:42].mean(axis=1).values, rtol=1e-12)
    # on day 42: the trade that restores 50/50 costs 10 basis points of what is traded
    before = growth.iloc[42].mean()
    drifted = (growth.iloc[42] / 2 / before).values
    assert paid.iloc[42] == pytest.approx(before * (1 - 0.001 * np.abs(0.5 - drifted).sum()), rel=1e-12)
    # and from then on both funds restart from 50/50
    step = (growth.iloc[43] / growth.iloc[42]).mean()
    assert paid.iloc[43] == pytest.approx(paid.iloc[42] * step, rel=1e-12)


def test_trend_switch_earns_tomorrow_what_it_chose_today():
    """Above the average through day 3, below from day 4: SPY earns days 1-4, SHY from day 5."""
    days = pd.bdate_range("2021-01-04", periods=8)
    spy = pd.Series([101, 102, 103, 104, 99, 98, 97, 96.0], index=days)
    shy = pd.Series([100, 100.1, 100.2, 100.3, 100.4, 100.5, 100.6, 100.7], index=days)
    prices = pd.DataFrame({"SPY": spy, "SHY": shy})
    average = pd.DataFrame({"SPY": 100.0, "SHY": 100.0}, index=days)
    curve = evaluate.trend_switch(prices, prices.pct_change(), average, days, cost=0.001)
    expected = [1.0]
    for k in range(1, 5):                                     # held SPY, including the fall on day 4
        expected.append(expected[-1] * spy.iloc[k] / spy.iloc[k - 1])
    expected[4] *= 1 - 2 * 0.001                              # switched at the close of day 4
    for k in range(5, 8):
        expected.append(expected[-1] * shy.iloc[k] / shy.iloc[k - 1])
    np.testing.assert_allclose(curve.values, expected, rtol=1e-12)
    free = evaluate.trend_switch(prices, prices.pct_change(), average, days, cost=0.0)
    assert free.iloc[-1] == pytest.approx(curve.iloc[-1] / (1 - 0.002))


def test_movement_counts_what_the_portfolio_did():
    table = pd.DataFrame({
        "date": ["2020-01-01", "2020-03-01", "2020-05-01", "2020-07-01"],
        "regime": ["RISK_ON", "RISK_ON", "DEFENSIVE", "DEFENSIVE"],
        "method": ["equal", "inv_vol", "growth_tilt_fallback", "fallback"],
        "QQQ": [0.5, 0.5, 0.5, 0.0], "SMH": [0.5, 0.48, 0.4, 0.0],
        "TLT": [0.0, 0.02, 0.1, 0.6], "GLD": [0.0, 0.0, 0.0, 0.4]})
    moved = evaluate.movement(table)
    assert moved["rebalances"] == 4 and moved["compared"] == 3
    assert moved["median_change_in_target_weights"] == pytest.approx(0.16)   # 0.04, 0.16, 1.8
    assert moved["below_5_percent"] == 1
    assert moved["by_regime"]["RISK_ON"]["growth_four"] == pytest.approx(0.99)
    assert moved["by_regime"]["DEFENSIVE"]["bonds_and_gold"] == pytest.approx(0.55)
    assert moved["defensive_still_mostly_growth"] == 1          # the 0.9 one
    assert moved["defensive_with_bonds_and_gold_over_30"] == 1
    assert moved["fallback_basket"] == 2
    assert list(evaluate.weights_of(table).columns) == ["QQQ", "SMH", "TLT", "GLD"]


def test_risk_on_calls_are_judged_against_the_base_rate():
    days = pd.bdate_range("2020-01-01", periods=60)
    spy = pd.Series(np.r_[np.linspace(100, 130, 30), np.linspace(130, 100, 30)], index=days)
    prices = pd.DataFrame({"SPY": spy})
    table = pd.DataFrame({"date": [days[0].strftime("%Y-%m-%d"), days[25].strftime("%Y-%m-%d"),
                                   days[50].strftime("%Y-%m-%d"), days[10].strftime("%Y-%m-%d")],
                          "regime": ["RISK_ON", "RISK_ON", "RISK_ON", "DEFENSIVE"]})
    judged = evaluate.risk_on_calls(table, prices, days)
    # day 0 -> day 21 is up, day 25 -> day 46 is down, day 50 has no outcome yet
    assert judged["calls_with_an_outcome"] == 2 and judged["followed_by_a_higher_spy"] == 1
    assert judged["share"] == 0.5
    ahead = (spy.shift(-21) / spy - 1).dropna()
    base = (ahead > 0).mean()
    assert judged["share_of_all_days"] == pytest.approx(base)
    # one win in two calls at this base rate: 1 - (chance of no win in two)
    assert judged["chance_of_at_least_this_many"] == pytest.approx(1 - (1 - base) ** 2)
    # every day: RISK_ON on the first 20 days (all followed by a rise or not, by construction)
    regimes = pd.Series(["RISK_ON"] * 20 + ["DEFENSIVE"] * 40, index=days)
    daily = evaluate.risk_on_days(regimes, prices)
    assert daily["risk_on_days"] == 20 and daily["other_days"] == len(ahead) - 20
    assert daily["share"] == pytest.approx((ahead.iloc[:20] > 0).mean())
    assert daily["share_on_other_days"] == pytest.approx((ahead.iloc[20:] > 0).mean())


def test_nudged_copy_changes_prices_in_the_tenth_decimal_place(market):
    copy = evaluate.nudged_copy(market, np.random.default_rng(0))
    ratio = (copy.prices / market.prices - 1).abs()
    assert 0 < ratio.max().max() < 1e-9
    assert copy.prices.index.equals(market.prices.index)
    assert copy.vix.equals(market.vix)
    same = evaluate.nudged_copy(market, np.random.default_rng(0), scale=0.0)
    assert same.prices.equals(market.prices) and same.features.equals(market.features)


def test_quick_runs_do_not_overwrite_the_tracked_results():
    assert evaluate.output_folder(None, quick=False) == "results"
    assert evaluate.output_folder(None, quick=True) == "results_quick"
    assert evaluate.output_folder("elsewhere", quick=True) == "elsewhere"


@pytest.fixture(scope="module")
def trained(market):
    classifier, probs = evaluate.train(market, purge=True)
    old_classifier, old_probs = evaluate.train(market, purge=False)
    return classifier, probs, old_classifier, old_probs


def test_jitter_of_size_zero_is_the_reference_run(market, trained):
    """The jitter runs must be the reference run in every respect but the prices."""
    classifier, probs, _, _ = trained
    curve, engine = evaluate.backtest(market, classifier, probs, "next_bar")
    still = evaluate.numerical_jitter(market, engine, probs, runs=1, scale=0.0, freeze="2020-06-30")
    assert still["largest_weight_change"] == 0 and still["largest_probability_change"] == 0
    assert still["largest_relative_price_change"] == 0
    assert still["cagr"]["median"] == pytest.approx(evaluate.curve_stats(curve)["cagr"], abs=1e-12)
    assert still["runs_above_the_reference_cagr"] == 0
    assert still["fallback_basket"]["median"] == still["fallback_basket_in_the_reference_run"]


def test_regime_every_day_agrees_with_the_backtest_on_rebalance_days(market, trained):
    classifier, probs, _, _ = trained
    curve, engine = evaluate.backtest(market, classifier, probs, "next_bar")
    regimes = evaluate.regime_every_day(market, classifier, probs, curve.index)
    for row in engine.weights_history:
        assert regimes.loc[row["date"]] == row["regime"]
    assert evaluate.decisions_differ(engine, engine) is False
    other, other_engine = evaluate.backtest(market, classifier, probs, "next_bar", start_offset=7)
    assert evaluate.decisions_differ(engine, other_engine) is True


@pytest.fixture(scope="module")
def small_evaluation(market):
    freeze = market.prices.index[-150].strftime("%Y-%m-%d")
    return evaluate.evaluate(market, offsets=3, jitter_runs=2, freeze=freeze, log=lambda *a: None)


def test_evaluation_runs_end_to_end_on_a_made_up_market(small_evaluation, tmp_path):
    summary, start_days, rebalances, curves, start_curves = small_evaluation
    json.dumps(summary)                                         # everything can be written out
    assert set(summary["rows"]) == {"frozen", "next_bar_fills_only", "training_gap_only",
                                    "corrected", "spy", "qqq", "equal_weight", "trend_switch",
                                    "first_allocation", "growth_four"}
    for row in summary["rows"].values():
        assert set(row) == {"full", "since_freeze"}
        assert row["since_freeze"]["days"] == summary["backtest"]["days_since_freeze"]
    assert summary["backtest"]["days_since_freeze"] == 149
    assert summary["backtest"]["years"] == pytest.approx((summary["backtest"]["days"] - 1) / 252)
    assert len(start_days) == 3 and list(start_days.start_offset) == [0, 1, 2]
    assert start_days.first_day.is_monotonic_increasing and start_days.first_day.is_unique
    assert summary["start_days"]["count"] == 3
    assert 1 <= summary["start_days"]["rank_of_default_on_sharpe"] <= 3
    assert summary["numerical_jitter"]["runs"] == 2
    assert summary["numerical_jitter"]["largest_probability_change"] < 1e-6
    assert 0 < summary["numerical_jitter"]["largest_relative_price_change"] < 1e-9   # prices really moved
    assert summary["rate_shock_guard"]["days_it_could_fire"] == 0
    assert len(rebalances) == summary["movement"]["rebalances"]
    assert list(rebalances.columns[:3]) == ["date", "regime", "method"]
    # all curves cover the same days
    assert all(curve.index.equals(curves["corrected"].index) for curve in curves.values())
    picture = tmp_path / "equity.png"
    evaluate.draw(curves, start_curves, picture, freeze=summary["freeze_date"])
    assert picture.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_each_row_is_what_its_name_says(market, trained, small_evaluation):
    """Rebuild the rows from prices, independently of the functions that made them."""
    summary, start_days, rebalances, curves, _ = small_evaluation
    classifier, probs, old_classifier, old_probs = trained
    rows = summary["rows"]
    dates = curves["corrected"].index
    growth = market.prices.loc[dates] / market.prices.loc[dates[0]]

    # buy and hold
    for key, ticker in (("spy", "SPY"), ("qqq", "QQQ")):
        np.testing.assert_allclose(curves[key].values, growth[ticker].values, rtol=1e-12)
        assert rows[key]["full"] == evaluate.curve_stats(growth[ticker])
    # equal weight means all eleven funds; until day 42 it is their average growth
    np.testing.assert_allclose(curves["equal_weight"].iloc[:42].values,
                               growth.iloc[:42].mean(axis=1).values, rtol=1e-12)
    # the growth basket is the four growth funds only
    np.testing.assert_allclose(curves["growth_four"].iloc[:42].values,
                               growth[["QQQ", "XLK", "SMH", "VGT"]].iloc[:42].mean(axis=1).values,
                               rtol=1e-12)
    # "first allocation" is the first rebalance's weights
    first = evaluate.weights_of(rebalances).iloc[0]
    np.testing.assert_allclose(curves["first_allocation"].iloc[:42].values,
                               (growth.iloc[:42] * first[growth.columns].values).sum(axis=1).values,
                               rtol=1e-9)
    assert not np.allclose(first.values, evaluate.weights_of(rebalances).iloc[-1].values)

    # the four strategy rows: which probabilities and which fills
    for key, (model, series, fills) in {
            "frozen": (old_classifier, old_probs, "same_bar"),
            "next_bar_fills_only": (old_classifier, old_probs, "next_bar"),
            "training_gap_only": (classifier, probs, "same_bar"),
            "corrected": (classifier, probs, "next_bar")}.items():
        curve, _ = evaluate.backtest(market, model, series, fills)
        np.testing.assert_allclose(curves[key].values, curve.values, rtol=1e-12)
    assert rows["frozen"]["full"]["cagr"] != rows["next_bar_fills_only"]["full"]["cagr"]

    # correlations carry the right labels
    daily = curves["corrected"].pct_change().dropna()
    for key, ticker in (("qqq", "QQQ"), ("spy", "SPY")):
        expected = daily.corr(market.returns[ticker].reindex(daily.index))
        assert summary["correlation_of_daily_returns"][key] == pytest.approx(expected)
    assert summary["correlation_of_daily_returns"]["qqq"] != summary["correlation_of_daily_returns"]["spy"]


def test_start_day_columns_are_what_their_names_say(market, trained, small_evaluation):
    summary, start_days, _, curves, start_curves = small_evaluation
    classifier, probs, old_classifier, old_probs = trained
    row = start_days.iloc[2]
    run, _ = evaluate.backtest(market, classifier, probs, "next_bar", start_offset=2)
    same_bar, _ = evaluate.backtest(market, classifier, probs, "same_bar", start_offset=2)
    no_gap, _ = evaluate.backtest(market, old_classifier, old_probs, "next_bar", start_offset=2)
    assert row.first_day == run.index[0].strftime("%Y-%m-%d") == curves["corrected"].index[2].strftime("%Y-%m-%d")
    assert row.cagr == pytest.approx(evaluate.curve_stats(run)["cagr"])
    assert row.cagr_same_bar_fills == pytest.approx(evaluate.curve_stats(same_bar)["cagr"])
    assert row.cagr_without_training_gap == pytest.approx(evaluate.curve_stats(no_gap)["cagr"])
    # QQQ and SPY are measured over that run's own days, not the default run's
    own = evaluate.curve_stats(evaluate.buy_and_hold(market.prices, "QQQ", run.index))
    assert row.qqq_cagr == pytest.approx(own["cagr"]) and row.qqq_sharpe == pytest.approx(own["sharpe"])
    assert row.qqq_cagr != pytest.approx(start_days.iloc[0].qqq_cagr, abs=1e-9)
    # the first row is the corrected default run
    assert start_days.cagr.iloc[0] == pytest.approx(summary["rows"]["corrected"]["full"]["cagr"])
    gained = start_days.cagr_same_bar_fills - start_days.cagr
    assert summary["same_bar_fills"]["cagr_gained_at_the_default_start_day"] == pytest.approx(gained.iloc[0])
    assert summary["same_bar_fills"]["cagr_gained"]["median"] == pytest.approx(gained.median())
    assert summary["training_gap"]["start_days_where_a_decision_changes"] == int(
        start_days.decisions_differ_without_training_gap.sum())


def test_penalty_diagnostic_really_changes_the_penalty(small_evaluation):
    summary = small_evaluation[0]
    diagnostic = summary["turnover_penalty_diagnostic"]
    assert set(diagnostic) == {"0.3", "0.0"}
    frozen_rule = summary["movement"]["median_change_in_target_weights"]
    assert diagnostic["0.0"]["median_change_in_target_weights"] > frozen_rule
    assert diagnostic["0.0"]["cagr"] != summary["rows"]["corrected"]["full"]["cagr"]


def test_each_start_day_is_run_with_the_right_forecasts_and_fills(market, monkeypatch):
    """
    On a made-up market the forecasts with and without the training gap can
    lead to the same portfolio, so comparing numbers cannot tell which were
    used. Record what evaluate() actually runs instead.
    """
    purged = {}
    real_train, real_backtest = evaluate.train, evaluate.backtest

    def train(dm, purge=True, config=None):
        classifier, probs = real_train(dm, purge=purge, config=config)
        purged[id(probs)] = purge
        return classifier, probs

    calls = []

    def backtest(dm, classifier, ml_probs, execution="next_bar", start_offset=0, config=None):
        if dm is market and config is None:
            calls.append((start_offset, purged[id(ml_probs)], execution))
        return real_backtest(dm, classifier, ml_probs, execution, start_offset, config)

    monkeypatch.setattr(evaluate, "train", train)
    monkeypatch.setattr(evaluate, "backtest", backtest)
    freeze = market.prices.index[-150].strftime("%Y-%m-%d")
    evaluate.evaluate(market, offsets=2, jitter_runs=1, freeze=freeze, log=lambda *a: None)
    # the four rows of the main table: (start day, training gap, fills)
    assert calls[:4] == [(0, False, "same_bar"), (0, False, "next_bar"),
                         (0, True, "same_bar"), (0, True, "next_bar")]
    # every later start day: corrected, then old fills, then old training
    assert calls[4:] == [(1, True, "next_bar"), (1, True, "same_bar"), (1, False, "next_bar")]
