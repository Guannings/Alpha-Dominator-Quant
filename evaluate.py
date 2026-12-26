"""
What do the frozen rules give when they are measured properly?

The trading rules in app.py have not changed since 7 February 2026. This
script runs them without the dashboard and writes the comparison the README
reports:

  * the first published behaviour (fills on the same bar) next to the
    corrected one (fills on the next bar, a 21-day gap in training),
  * simple alternatives over the same days: SPY, QQQ, the eleven funds in
    equal weight, SPY above its 200-day average, and two fixed baskets,
  * the months since the rules were frozen, which they were never tuned on,
  * every possible start day of the 42-day rebalance cycle, each one also with
    the old fills and with the old training, so no claim rests on one day,
  * how much the portfolio actually moves at each rebalance,
  * how often a RISK_ON call was right, against how often SPY rose anyway, and
  * what happens when every price is changed by about one part in ten
    billion, far below anything a price feed distinguishes.

Usage:
    python evaluate.py                      # prices to today, about 12 minutes
    python evaluate.py --end 2026-12-25     # prices up to (not including) that day
    python evaluate.py --quick              # 6 start days and 4 jitter runs, 2 minutes

Prices are downloaded from Yahoo Finance once and kept in data_cache/ (not
tracked), so a second run with the same --end reuses them. Results go to
results/ (tracked): summary.json, start_days.csv, rebalances.csv, equity.png.
A --quick run goes to results_quick/ (not tracked) unless --out says otherwise.
"""

import argparse
import dataclasses
import json
import logging
import os
import warnings
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402

warnings.filterwarnings("ignore")
import app  # noqa: E402

FREEZE_DATE = "2026-02-07"      # last change to the trading rules in app.py
CYCLE = 42                      # trading days between rebalances
COST = 0.001                    # 10 basis points per unit of turnover, as in app.py
RISK_FREE = 0.04                # as in StrategyConfig
GROWTH_FOUR = ["QQQ", "XLK", "SMH", "VGT"]
SAFE_FOUR = ["TLT", "IEF", "SHY", "GLD"]
LABEL_COLUMNS = ["date", "regime", "method"]
# what the optimiser reports when no solver run was accepted and a fixed basket was used
FALLBACK_METHODS = ("growth_tilt_fallback", "fallback")


# ----------------------------------------------------------------- data
def load_market(end=None, cache_dir="data_cache", config=None):
    """Prices from Yahoo Finance, cached on disk by end date."""
    config = config or app.StrategyConfig()
    end = end or datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(cache_dir, f"closes_to_{end}.csv")
    dm = app.DataManager(start_date="2010-01-01", end_date=end, config=config)
    if os.path.exists(path):
        table = pd.read_csv(path, index_col=0, parse_dates=True)
        dm.set_prices(table.drop(columns=["VIX"]), table["VIX"])
    else:
        dm.load_data()
        os.makedirs(cache_dir, exist_ok=True)
        dm.prices.assign(VIX=dm.vix).to_csv(path)
    dm.engineer_features()
    return dm


# ------------------------------------------------------------- strategy
def train(dm, purge=True, config=None):
    classifier = app.AdaptiveRegimeClassifier(config or dm.config)
    _, returns, features, *_ = dm.get_aligned_data()
    return classifier, classifier.walk_forward_train(features, returns["SPY"], purge=purge)


def backtest(dm, classifier, ml_probs, execution="next_bar", start_offset=0, config=None):
    """One run of the strategy. Returns (daily value of 1 invested, engine)."""
    config = config or dm.config
    prices, returns, features, _, sma_200, above_sma, raw_mom, rs, vols, ir = dm.get_aligned_data()
    optimizer = app.AlphaDominatorOptimizer(dm.all_tickers, dm.get_asset_categories(), config)
    engine = app.BacktestEngine(config)
    results = engine.run(prices, returns, features, ml_probs, sma_200, above_sma, raw_mom, rs,
                         vols, ir, classifier, optimizer, execution=execution,
                         start_offset=start_offset)
    return results["Portfolio"] / engine.initial_capital, engine


def regime_every_day(dm, classifier, ml_probs, dates):
    """The regime rule applied to every day, not only the rebalance days."""
    _, _, features, _, _, above_sma, *_ = dm.get_aligned_data()
    regimes = []
    for date in dates:
        prob = ml_probs.loc[date]
        regimes.append(classifier.get_regime(
            0.5 if np.isnan(prob) else prob, above_sma.loc[date, "SPY"],
            features.loc[date, "realized_vol"], features.loc[date, "tlt_momentum"],
            features.loc[date, "equity_risk_premium"]))
    return pd.Series(regimes, index=dates)


# --------------------------------------------------- simple alternatives
def buy_and_hold(prices, ticker, dates):
    series = prices[ticker].reindex(dates)
    return series / series.iloc[0]


def fixed_basket(returns, weights, dates, cycle=CYCLE, cost=COST):
    """Bought at the first close, drifting, brought back to `weights` every `cycle` days."""
    target = np.array([weights.get(c, 0.0) for c in returns.columns], dtype=float)
    target = target / target.sum()
    holdings, value, out = target.copy(), 1.0, []
    for k, date in enumerate(dates):
        if k > 0:
            holdings = holdings * (1 + returns.loc[date].values)
            value = holdings.sum()
        if k % cycle == 0:
            value -= value * np.abs(target - holdings / value).sum() * cost
            holdings = target * value
        out.append(value)
    return pd.Series(out, index=dates)


def trend_switch(prices, returns, sma_200, dates, risky="SPY", safe="SHY", cost=COST):
    """
    In `risky` while it closes above its 200-day average, otherwise in `safe`.

    The same timing as the rules: the choice is made at a day's close and
    first earns the next day's return.
    """
    above = (prices[risky] > sma_200[risky]).reindex(dates)
    value, held, out = 1.0, None, []
    for k, date in enumerate(dates):
        if k > 0:
            value *= 1 + returns.loc[date, held]     # what was held at yesterday's close
        wanted = risky if above.loc[date] else safe  # decided at today's close
        if wanted != held:
            if held is not None:
                value *= 1 - 2 * cost                # sell one fund, buy the other
            held = wanted
        out.append(value)
    return pd.Series(out, index=dates)


# -------------------------------------------------------------- measures
def curve_stats(curve):
    """
    CAGR, volatility, Sharpe as app.py defines it, worst drawdown, total return.

    Measured from the curve's first value, so the cost of the very first
    purchase (and, with same-bar fills, the first day's return) is left out
    for every row alike. The dashboard counts them, which is why it prints a
    CAGR about 0.1 point lower than this for the same run.
    """
    curve = curve / curve.iloc[0]
    daily = curve.pct_change().dropna()
    years = len(daily) / 252
    cagr = curve.iloc[-1] ** (1 / years) - 1
    vol = daily.std() * np.sqrt(252)
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float((cagr - RISK_FREE) / vol),
            "max_drawdown": float((curve / curve.cummax() - 1).min()),
            "total_return": float(curve.iloc[-1] - 1), "days": int(len(daily))}


def since(curve, date):
    """The curve from the last close on or before `date`."""
    date = pd.Timestamp(date)
    before = curve[curve.index <= date]
    if before.empty:
        return curve
    return pd.concat([before.iloc[-1:], curve[curve.index > date]])


def both_windows(curve, freeze=FREEZE_DATE):
    return {"full": curve_stats(curve), "since_freeze": curve_stats(since(curve, freeze))}


def rebalance_table(engine):
    rows = [{"date": r["date"].strftime("%Y-%m-%d"), "regime": r["regime"], "method": r["method"],
             **r["weights"]} for r in engine.weights_history]
    return pd.DataFrame(rows).fillna(0.0)


def weights_of(rebalances):
    return rebalances.drop(columns=[c for c in LABEL_COLUMNS if c in rebalances])


def movement(rebalances):
    """How far the target weights move at each rebalance, and what each regime holds."""
    weights = weights_of(rebalances)
    change = weights.diff().abs().sum(axis=1).iloc[1:]
    growth = weights[[c for c in GROWTH_FOUR if c in weights]].sum(axis=1)
    safe = weights[[c for c in SAFE_FOUR if c in weights]].sum(axis=1)
    regimes = {}
    for regime, rows in rebalances.groupby("regime"):
        regimes[regime] = {"rebalances": int(len(rows)),
                           "growth_four": float(growth.loc[rows.index].mean()),
                           "bonds_and_gold": float(safe.loc[rows.index].mean())}
    defensive = rebalances["regime"] == "DEFENSIVE"
    methods = rebalances["method"] if "method" in rebalances else pd.Series("", index=rebalances.index)
    return {"rebalances": int(len(rebalances)),
            "median_change_in_target_weights": float(change.median()),
            "below_5_percent": int((change < 0.05).sum()),
            "compared": int(len(change)),
            "by_regime": regimes,
            "defensive_still_mostly_growth": int((growth[defensive] > 0.8).sum()),
            "defensive_with_bonds_and_gold_over_30": int((safe[defensive] > 0.3).sum()),
            "fallback_basket": int(methods.isin(FALLBACK_METHODS).sum())}


def risk_on_calls(rebalances, prices, dates, horizon=21):
    """
    How often a RISK_ON call was followed by a higher SPY `horizon` trading days
    later (the app's "Sniper Score"), next to how often SPY was higher that
    much later on any day of the backtest. Calls too recent to have an outcome
    are left out.
    """
    spy = prices["SPY"].reindex(dates)
    ahead = (spy.shift(-horizon) / spy - 1).dropna()
    calls = pd.to_datetime(rebalances.loc[rebalances["regime"] == "RISK_ON", "date"])
    judged = [d for d in calls if d in ahead.index]
    wins = int(sum(ahead.loc[d] > 0 for d in judged))
    base_rate = float((ahead > 0).mean())
    # chance of at least this many wins from calls no better than the base rate
    by_chance = float(binom.sf(wins - 1, len(judged), base_rate)) if judged else float("nan")
    return {"calls_with_an_outcome": int(len(judged)), "followed_by_a_higher_spy": wins,
            "share": float(wins / len(judged)) if judged else float("nan"),
            "share_of_all_days": base_rate, "chance_of_at_least_this_many": by_chance}


def risk_on_days(regimes, prices, horizon=21):
    """The same question asked of every day the rule says RISK_ON, not one day in 42."""
    spy = prices["SPY"].reindex(regimes.index)
    ahead = (spy.shift(-horizon) / spy - 1).dropna()
    on = regimes.loc[ahead.index] == "RISK_ON"
    return {"risk_on_days": int(on.sum()), "share": float((ahead[on] > 0).mean()),
            "other_days": int((~on).sum()), "share_on_other_days": float((ahead[~on] > 0).mean())}


def decisions_differ(engine_a, engine_b):
    """True if two runs chose a different regime or different weights at any rebalance."""
    a, b = engine_a.weights_history, engine_b.weights_history
    if len(a) != len(b):
        return True
    for x, y in zip(a, b):
        if x["regime"] != y["regime"]:
            return True
        if max(abs(x["weights"][k] - y["weights"][k]) for k in x["weights"]) > 1e-9:
            return True
    return False


def nudged_copy(dm, rng, scale=1e-10):
    """The same market with every price multiplied by 1 + scale x (a standard normal draw)."""
    prices = dm.prices * (1 + scale * rng.standard_normal(dm.prices.shape))
    copy = app.DataManager(start_date=dm.start_date, end_date=dm.end_date, config=dm.config)
    copy.set_prices(prices, dm.vix)
    copy.engineer_features()
    return copy


def numerical_jitter(dm, reference_engine, reference_probs, runs=20, scale=1e-10, seed=0,
                     freeze=FREEZE_DATE):
    """
    Rerun the corrected default backtest on prices that differ from the real
    ones only in about the tenth decimal place. A stable calculation returns
    the same portfolio; this one does not. The optimiser keeps a solver run
    only if the solver reports success; when none of its three starts does, it
    drops their answers and buys a fixed basket instead. Whether a start is
    flagged as converged can turn on the last bits of the inputs.
    """
    rng = np.random.default_rng(seed)
    reference = rebalance_table(reference_engine)
    reference_weights = weights_of(reference)
    rows = []
    for _ in range(runs):
        copy = nudged_copy(dm, rng, scale)
        classifier, probs = train(copy, purge=True)
        curve, engine = backtest(copy, classifier, probs, "next_bar")
        table = rebalance_table(engine)
        stats = curve_stats(curve)
        rows.append({"cagr": stats["cagr"], "sharpe": stats["sharpe"],
                     "since_freeze": curve_stats(since(curve, freeze))["total_return"],
                     "largest_weight_change": float((weights_of(table) - reference_weights).abs().max().max()),
                     "largest_probability_change": float((probs - reference_probs).abs().max()),
                     "largest_price_change": float((copy.prices / dm.prices - 1).abs().max().max()),
                     "fallback_basket": int(table["method"].isin(FALLBACK_METHODS).sum())})
    table = pd.DataFrame(rows)
    spread = lambda column: {k: float(getattr(table[column], k)()) for k in ("min", "median", "max")}
    return {"runs": int(runs), "relative_size_of_the_change": scale,
            "cagr": spread("cagr"), "sharpe": spread("sharpe"), "since_freeze": spread("since_freeze"),
            "runs_with_a_weight_moved_by_over_5_points": int((table.largest_weight_change > 0.05).sum()),
            "largest_weight_change": float(table.largest_weight_change.max()),
            "largest_probability_change": float(table.largest_probability_change.max()),
            "largest_relative_price_change": float(table.largest_price_change.max()),
            "fallback_basket": spread("fallback_basket"),
            "fallback_basket_in_the_reference_run": int(reference["method"].isin(FALLBACK_METHODS).sum()),
            "runs_above_the_reference_cagr": int((table.cagr > curve_stats(
                pd.Series(reference_engine.portfolio_values, index=reference_engine.dates))["cagr"]).sum())}


# ------------------------------------------------------------------ main
def evaluate(dm, offsets=CYCLE, jitter_runs=20, freeze=FREEZE_DATE, log=print):
    prices, returns, features, _, sma_200, *_ = dm.get_aligned_data()
    config = dm.config

    log("training (first published behaviour, then with the 21-day gap)")
    old_classifier, old_probs = train(dm, purge=False)
    classifier, probs = train(dm, purge=True)

    log("backtests")
    frozen, _ = backtest(dm, old_classifier, old_probs, "same_bar")
    fills_only, fills_only_engine = backtest(dm, old_classifier, old_probs, "next_bar")
    gap_only, _ = backtest(dm, classifier, probs, "same_bar")
    corrected, engine = backtest(dm, classifier, probs, "next_bar")
    dates = corrected.index
    rebalances = rebalance_table(engine)
    first_allocation = dict(weights_of(rebalances).iloc[0])

    curves = {
        "frozen": frozen,
        "next_bar_fills_only": fills_only,
        "training_gap_only": gap_only,
        "corrected": corrected,
        "spy": buy_and_hold(prices, "SPY", dates),
        "qqq": buy_and_hold(prices, "QQQ", dates),
        "equal_weight": fixed_basket(returns, {c: 1.0 for c in prices.columns}, dates),
        "trend_switch": trend_switch(prices, returns, sma_200, dates),
        "first_allocation": fixed_basket(returns, first_allocation, dates),
        "growth_four": fixed_basket(returns, {c: 1.0 for c in GROWTH_FOUR}, dates),
    }
    rows = {name: both_windows(curve, freeze) for name, curve in curves.items()}

    daily = corrected.pct_change().dropna()
    growth_daily = curves["growth_four"].pct_change().dropna()
    correlation = {"growth_four": float(daily.corr(growth_daily)),
                   "qqq": float(daily.corr(returns["QQQ"].reindex(daily.index))),
                   "spy": float(daily.corr(returns["SPY"].reindex(daily.index)))}

    log(f"start days (0 to {offsets - 1}), each with the old fills and the old training too")
    start_rows, start_curves = [], {}
    for offset in range(offsets):
        if offset == 0:
            curve, run, same_bar, no_gap, no_gap_run = corrected, engine, gap_only, fills_only, fills_only_engine
        else:
            curve, run = backtest(dm, classifier, probs, "next_bar", start_offset=offset)
            same_bar, _ = backtest(dm, classifier, probs, "same_bar", start_offset=offset)
            no_gap, no_gap_run = backtest(dm, old_classifier, old_probs, "next_bar", start_offset=offset)
        full, recent = curve_stats(curve), curve_stats(since(curve, freeze))
        qqq = curve_stats(buy_and_hold(prices, "QQQ", curve.index))
        spy = curve_stats(buy_and_hold(prices, "SPY", curve.index))
        calls = risk_on_calls(rebalance_table(run), prices, curve.index)
        start_rows.append({
            "start_offset": offset, "first_day": curve.index[0].strftime("%Y-%m-%d"),
            "cagr": full["cagr"], "vol": full["vol"], "sharpe": full["sharpe"],
            "max_drawdown": full["max_drawdown"], "since_freeze": recent["total_return"],
            "qqq_cagr": qqq["cagr"], "qqq_sharpe": qqq["sharpe"],
            "spy_cagr": spy["cagr"], "spy_sharpe": spy["sharpe"],
            "cagr_same_bar_fills": curve_stats(same_bar)["cagr"],
            "cagr_without_training_gap": curve_stats(no_gap)["cagr"],
            "sharpe_without_training_gap": curve_stats(no_gap)["sharpe"],
            "decisions_differ_without_training_gap": bool(decisions_differ(run, no_gap_run)),
            "risk_on_calls": calls["calls_with_an_outcome"], "risk_on_share": calls["share"]})
        start_curves[offset] = curve
    start_days = pd.DataFrame(start_rows)
    fills_gap = start_days.cagr_same_bar_fills - start_days.cagr
    gap_change = start_days.cagr_without_training_gap - start_days.cagr
    spread = lambda series: {k: float(getattr(series, k)()) for k in ("min", "median", "max")}

    log("turnover penalty (a diagnostic, not one of the frozen rules)")
    penalty = {}
    for value in (0.3, 0.0):
        changed = dataclasses.replace(config, turnover_penalty=value)
        curve, changed_engine = backtest(dm, classifier, probs, "next_bar", config=changed)
        moved = movement(rebalance_table(changed_engine))
        penalty[str(value)] = {**curve_stats(curve),
                               "median_change_in_target_weights": moved["median_change_in_target_weights"],
                               "defensive_still_mostly_growth": moved["defensive_still_mostly_growth"]}

    log(f"numerical jitter ({jitter_runs} runs)")
    jitter = numerical_jitter(dm, engine, probs, runs=jitter_runs, freeze=freeze)

    erp = features["equity_risk_premium"]
    calls = risk_on_calls(rebalances, prices, dates)
    calls["every_day"] = risk_on_days(regime_every_day(dm, classifier, probs, dates), prices)
    calls["across_start_days"] = spread(start_days.risk_on_share)
    summary = {
        "data": {"first_day": prices.index[0].strftime("%Y-%m-%d"),
                 "last_day": prices.index[-1].strftime("%Y-%m-%d"),
                 "tickers": list(prices.columns)},
        "freeze_date": freeze,
        "backtest": {"first_day": dates[0].strftime("%Y-%m-%d"),
                     "last_day": dates[-1].strftime("%Y-%m-%d"),
                     "days": int(len(dates)),
                     "years": float((len(dates) - 1) / 252),
                     "days_since_freeze": int((dates > pd.Timestamp(freeze)).sum()),
                     "rebalances_since_freeze": int((pd.to_datetime(rebalances["date"])
                                                     > pd.Timestamp(freeze)).sum())},
        "rows": rows,
        "probabilities": {"correlation_with_and_without_gap": float(old_probs.corr(probs)),
                          "mean_absolute_difference": float((old_probs - probs).abs().mean())},
        "movement": movement(rebalances),
        "risk_on_calls": calls,
        "correlation_of_daily_returns": correlation,
        "rate_shock_guard": {"days": int(len(erp)), "days_it_could_fire": int((erp < 0).sum()),
                             "lowest_equity_risk_premium": float(erp.min())},
        "start_days": {
            "count": int(len(start_days)),
            "cagr": spread(start_days.cagr),
            "sharpe": spread(start_days.sharpe),
            "since_freeze": spread(start_days.since_freeze),
            "beat_qqq_on_sharpe": int((start_days.sharpe > start_days.qqq_sharpe).sum()),
            "beat_qqq_on_cagr": int((start_days.cagr > start_days.qqq_cagr).sum()),
            "beat_spy_on_sharpe": int((start_days.sharpe > start_days.spy_sharpe).sum()),
            "rank_of_default_on_sharpe": int((start_days.sharpe > start_days.sharpe.iloc[0]).sum()) + 1,
        },
        "same_bar_fills": {
            "cagr_gained_at_the_default_start_day": float(fills_gap.iloc[0]),
            "cagr_gained": spread(fills_gap),
            "start_days_where_they_lost": int((fills_gap < 0).sum()),
            "rank_of_default": int((fills_gap > fills_gap.iloc[0]).sum()) + 1,
        },
        "training_gap": {
            "start_days_where_a_decision_changes": int(start_days.decisions_differ_without_training_gap.sum()),
            "cagr_change_without_it": spread(gap_change),
            "cagr_without_it": spread(start_days.cagr_without_training_gap),
            "beat_qqq_on_sharpe_without_it": int((start_days.sharpe_without_training_gap
                                                  > start_days.qqq_sharpe).sum()),
        },
        "turnover_penalty_diagnostic": penalty,
        "numerical_jitter": jitter,
    }
    return summary, start_days, rebalances, curves, start_curves


def draw(curves, start_curves, out_path, freeze=FREEZE_DATE):
    """Growth of 1 from the latest of the start days, log scale."""
    common = max(curve.index[0] for curve in start_curves.values())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for offset, curve in start_curves.items():
        part = curve[curve.index >= common]
        ax.plot(part.index, part / part.iloc[0], color="#b0b0b0", linewidth=0.6,
                label="the rules, every other start day" if offset == 1 else None)
    for name, label, color, width in (("corrected", "the rules, default start day", "#1f4e78", 2.0),
                                      ("qqq", "QQQ", "#c0504d", 1.4),
                                      ("spy", "SPY", "#4f8f4f", 1.4),
                                      ("first_allocation", "first allocation, held", "#7f5fa8", 1.2)):
        part = curves[name][curves[name].index >= common]
        ax.plot(part.index, part / part.iloc[0], color=color, linewidth=width, label=label)
    ax.axvline(pd.Timestamp(freeze), color="black", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.text(pd.Timestamp(freeze), ax.get_ylim()[0] * 1.03, " rules frozen", fontsize=9,
            va="bottom", ha="left")
    ax.set_ylabel("growth of 1 (log scale)")
    ax.set_title("Frozen rules with corrected fills, against simple alternatives")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def output_folder(out, quick):
    """results/ is tracked and holds the full run; a quick run must not overwrite it."""
    return out or ("results_quick" if quick else "results")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", default=None, help="download prices up to this day (YYYY-MM-DD)")
    parser.add_argument("--out", default=None,
                        help="output folder (default: results, or results_quick with --quick)")
    parser.add_argument("--cache", default="data_cache")
    parser.add_argument("--quick", action="store_true",
                        help="6 start days instead of 42, 4 jitter runs instead of 20")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    out = output_folder(args.out, args.quick)

    dm = load_market(args.end, args.cache)
    summary, start_days, rebalances, curves, start_curves = evaluate(
        dm, 6 if args.quick else CYCLE, 4 if args.quick else 20)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    start_days.round(6).to_csv(os.path.join(out, "start_days.csv"), index=False, lineterminator="\n")
    rebalances.round(4).to_csv(os.path.join(out, "rebalances.csv"), index=False, lineterminator="\n")
    draw(curves, start_curves, os.path.join(out, "equity.png"))
    print(f"wrote summary.json, start_days.csv, rebalances.csv and equity.png to {out}/")


if __name__ == "__main__":
    main()
