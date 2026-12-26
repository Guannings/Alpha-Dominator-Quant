"""The classifier's training window, the regime rule, and the whole pipeline's use of time."""

import numpy as np
import pandas as pd
import pytest

import app
from conftest import build_market


def train(dm, purge):
    classifier = app.AdaptiveRegimeClassifier(dm.config)
    _, returns, features, *_ = dm.get_aligned_data()
    return classifier, classifier.walk_forward_train(features, returns["SPY"], purge=purge)


def run_pipeline(dm, purge=True):
    classifier, probs = train(dm, purge)
    prices, returns, features, _, sma_200, above_sma, raw_mom, rs, vols, ir = dm.get_aligned_data()
    optimizer = app.AlphaDominatorOptimizer(dm.all_tickers, dm.get_asset_categories(), dm.config)
    engine = app.BacktestEngine(dm.config)
    results = engine.run(prices, returns, features, probs, sma_200, above_sma, raw_mom, rs, vols,
                         ir, classifier, optimizer)
    return classifier, probs, results, engine


def with_a_different_future(raw_prices, cut, seed=99):
    """The same market up to and including `cut`; after it, different prices and VIX."""
    prices, vix = raw_prices
    rng = np.random.default_rng(seed)
    later = prices.index > cut
    steps = np.exp(np.cumsum(0.02 * rng.standard_normal((later.sum(), prices.shape[1])), axis=0))
    changed = prices.copy()
    changed.loc[later] = prices.loc[cut].values * steps
    changed_vix = vix.copy()
    changed_vix.loc[later] = 12 + 20 * rng.random(later.sum())
    return changed, changed_vix


@pytest.fixture(scope="module")
def baseline(market):
    return run_pipeline(market)


@pytest.fixture(scope="module")
def cut(baseline):
    """Five trading days into the third test window: inside a year the model must predict."""
    classifier, probs, _, _ = baseline
    start = classifier.train_windows[2][0]
    return probs.index[probs.index.get_loc(start) + 5]


def test_past_results_do_not_change_when_later_prices_do(market, raw_prices, baseline, cut):
    """
    Replace everything after `cut` with different prices. Probabilities, regimes,
    weights and the account's value up to `cut` must come out exactly as before.
    """
    _, probs, results, engine = baseline
    changed = build_market(*with_a_different_future(raw_prices, cut))
    _, new_probs, new_results, new_engine = run_pipeline(changed)
    assert not np.allclose(changed.prices.loc[changed.prices.index > cut],
                           market.prices.loc[market.prices.index > cut])
    pd.testing.assert_series_equal(probs.loc[:cut], new_probs.loc[:cut])
    assert len(results.loc[:cut]) > 200
    pd.testing.assert_frame_equal(results.loc[:cut], new_results.loc[:cut])
    before = [r for r in engine.weights_history if r["date"] <= cut]
    new_before = [r for r in new_engine.weights_history if r["date"] <= cut]
    assert len(before) == len(new_before) > 5
    for old, new in zip(before, new_before):
        assert old["date"] == new["date"] and old["regime"] == new["regime"]
        assert old["weights"] == new["weights"]
    # and the future really was different: the paths part ways after the cut
    assert not np.allclose(results["Portfolio"].iloc[-1], new_results["Portfolio"].iloc[-1])


def test_indicators_and_features_up_to_a_date_do_not_depend_on_later_prices(market, raw_prices, cut):
    changed = build_market(*with_a_different_future(raw_prices, cut))
    pd.testing.assert_frame_equal(market.features.loc[:cut], changed.features.loc[:cut])
    for name in ("sma_200", "above_sma", "raw_momentum", "relative_strength",
                 "information_ratio", "asset_volatilities"):
        pd.testing.assert_frame_equal(getattr(market, name).loc[:cut], getattr(changed, name).loc[:cut])
    assert not market.features.loc[cut:].iloc[5:].equals(changed.features.loc[cut:].iloc[5:])


def test_first_published_training_used_returns_from_inside_the_test_window(market, raw_prices, cut):
    """Without the gap, the model's forecasts before `cut` move when prices after it change."""
    _, probs = train(market, purge=False)
    changed = build_market(*with_a_different_future(raw_prices, cut))
    _, new_probs = train(changed, purge=False)
    window = probs.loc[:cut].dropna().index[-6:]
    assert (probs.loc[window] - new_probs.loc[window]).abs().max() > 1e-6


def test_training_stops_before_the_test_window(market, baseline):
    classifier, probs, _, _ = baseline
    dates = market.get_aligned_data()[2].index
    assert len(classifier.train_windows) >= 4
    for first_test_day, last_training_day in classifier.train_windows:
        gap = dates.get_loc(first_test_day) - dates.get_loc(last_training_day)
        assert gap == 22            # 21 days of label horizon lie between them
    old, _ = train(market, purge=False)
    for first_test_day, last_training_day in old.train_windows:
        assert dates.get_loc(first_test_day) - dates.get_loc(last_training_day) == 1
    # the newest days have no outcome yet; they are still forecast
    assert probs.iloc[-21:].notna().all()


def test_days_with_no_outcome_yet_have_no_label(market, baseline):
    classifier, _, _, _ = baseline
    labels = classifier.labels
    assert labels.iloc[-21:].isna().all()                  # their 21 days have not all happened
    assert labels.iloc[20:-21].notna().all()
    assert set(labels.dropna().unique()) == {0.0, 1.0}
    old, _ = train(market, purge=False)
    assert (old.labels.iloc[-21:] == 0).all()              # the first version called them "down"
    # the label of a day is SPY's return over the NEXT 21 days
    spy = market.get_aligned_data()[1]["SPY"]
    day = labels.index[500]
    position = spy.index.get_loc(day)
    assert labels.loc[day] == float(spy.iloc[position + 1:position + 22].sum() > 0)


def test_scores_are_measured(market, baseline):
    """Refit the first window from scratch and compare with the stored scores."""
    classifier, _, _, _ = baseline
    assert len(classifier.train_scores) == len(classifier.test_scores) == len(classifier.window_dates)
    assert set(classifier.selected_rebalance_periods) == {42}   # was the constant 63
    features = market.get_aligned_data()[2]
    labels = classifier.labels
    first_test_day, last_training_day = classifier.train_windows[0]
    train_days = features.loc[:last_training_day].index
    train_days = train_days[labels.loc[train_days].notna().values]
    test_days = features.loc[first_test_day:].index[:252]
    fresh = app.AdaptiveRegimeClassifier(market.config)
    fresh.model_alpha.fit(features.loc[train_days], labels.loc[train_days].astype(int))
    fresh.model_beta.fit(features.loc[train_days], labels.loc[train_days].astype(int))

    def accuracy(days):
        calls = fresh._consensus(fresh.model_alpha.predict_proba(features.loc[days])[:, 1],
                                 fresh.model_beta.predict_proba(features.loc[days])[:, 1],
                                 features.loc[days, "trend_score"])
        return float(np.mean(calls == labels.loc[days].values))

    assert classifier.train_scores[0] == pytest.approx(accuracy(train_days))    # was 0.65
    assert classifier.test_scores[0] == pytest.approx(accuracy(test_days))
    assert classifier.train_scores[0] != pytest.approx(classifier.test_scores[0])


def test_regime_rule():
    rule = app.AdaptiveRegimeClassifier(app.StrategyConfig()).get_regime
    assert rule(0.60, True, 0.10) == "RISK_ON"
    assert rule(0.50, True, 0.10) == "RISK_REDUCED"
    assert rule(0.90, False, 0.10) == "DEFENSIVE"          # SPY below its 200-day average
    assert rule(0.90, True, 0.40) == "DEFENSIVE"           # VIX above 35
    assert rule(0.60, True, 0.20) == "DEFENSIVE"           # VIX above 18 and probability under 0.75
    assert rule(0.80, True, 0.20) == "RISK_ON"


def test_threshold_slider_reaches_the_rule():
    strict = app.AdaptiveRegimeClassifier(app.StrategyConfig(ml_threshold=0.70))
    assert strict.get_regime(0.60, True, 0.10) == "RISK_REDUCED"
    assert strict.get_regime(0.75, True, 0.10) == "RISK_ON"


def test_rate_shock_guard_needs_a_value_its_input_never_takes(market):
    """
    The guard fires when bonds have fallen AND the "equity risk premium" is
    negative. That feature is (one-year average price / price) - 0.04, which is
    negative only when SPY stands above 25 times its own one-year average.
    """
    rule = app.AdaptiveRegimeClassifier(app.StrategyConfig()).get_regime
    assert rule(0.90, True, 0.10, tlt_momentum=-0.10, equity_risk_premium=-0.01) == "DEFENSIVE"
    assert rule(0.90, True, 0.10, tlt_momentum=-0.10, equity_risk_premium=0.5) == "RISK_ON"
    premium = market.features["equity_risk_premium"]
    assert premium.min() > 0.3
    spy = market.prices["SPY"]
    rebuilt = spy.rolling(252).mean() / spy - 0.04
    pd.testing.assert_series_equal(premium.loc[rebuilt.dropna().index], rebuilt.dropna(),
                                   check_names=False)
