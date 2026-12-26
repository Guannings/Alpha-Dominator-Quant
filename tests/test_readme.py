"""
The README's numbers against results/.

Every table row and every sentence-level figure in the README's top section is
rebuilt here from results/summary.json, start_days.csv and rebalances.csv and
must appear in the README word for word. Rerunning evaluate.py on newer prices
therefore fails these tests until the README is brought up to date.
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())
START_DAYS = pd.read_csv(ROOT / "results" / "start_days.csv")
REBALANCES = pd.read_csv(ROOT / "results" / "rebalances.csv")

LABELS = [("frozen", "The rules as first published (same-day fills)"),
          ("corrected", "**The rules, fills corrected**"),
          ("spy", "SPY, bought and held"),
          ("qqq", "QQQ, bought and held"),
          ("equal_weight", "The eleven funds in equal weight"),
          ("trend_switch", "SPY above its 200-day average, otherwise SHY"),
          ("first_allocation", "The rules' own first allocation, held throughout"),
          ("growth_four", "QQQ, XLK, SMH and VGT in equal parts")]


def pct(x, digits=1, sign=False):
    """12.3%, with a real minus sign, and a plus sign when asked."""
    text = f"{abs(100 * x):.{digits}f}%"
    if x < 0:
        return "−" + text
    return ("+" + text) if sign else text


def day(text):
    d = datetime.strptime(text, "%Y-%m-%d")
    return f"{d.day} {d:%B %Y}"


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def table_rows():
    rows = []
    for key, label in LABELS:
        full, recent = SUMMARY["rows"][key]["full"], SUMMARY["rows"][key]["since_freeze"]
        rows.append(f"| {label} | {pct(full['cagr'])} | {pct(full['vol'])} | {full['sharpe']:.2f} | "
                    f"{pct(full['max_drawdown'])} | {pct(recent['total_return'], sign=True)} |")
    return rows


def points(x, sign=True):
    """A difference between two percentages, in points: +2.0, −1.5."""
    text = f"{abs(100 * x):.1f}"
    return ("−" if x < 0 else "+" if sign else "") + text


def facts():
    s, rows = SUMMARY, SUMMARY["rows"]
    f = {}
    f["dates"] = (f"Prices are Yahoo Finance closes up to {day(s['data']['last_day'])}. The backtest "
                  f"runs from {day(s['backtest']['first_day'])} to {day(s['backtest']['last_day'])}")
    f["freeze window"] = (f"the {s['backtest']['days_since_freeze']} trading days after "
                          f"{day(s['freeze_date'])}, which hold {s['backtest']['rebalances_since_freeze']} "
                          f"rebalances")

    # --- 1. fills and the training gap, at the default start day and across all of them
    old, new = rows["frozen"]["full"], rows["corrected"]["full"]
    fills, count = s["same_bar_fills"], s["start_days"]["count"]
    assert abs(fills["cagr_gained_at_the_default_start_day"] - (old["cagr"] - new["cagr"])) < 1e-9
    f["fills default"] = (f"worth {points(fills['cagr_gained_at_the_default_start_day'], sign=False)} "
                          f"points of CAGR ({pct(old['cagr'])} → {pct(new['cagr'])}, Sharpe "
                          f"{old['sharpe']:.2f} → {new['sharpe']:.2f})")
    f["fills rank"] = f"the {ordinal(fills['rank_of_default'])} largest gain of the {count} start days"
    f["fills spread"] = (f"a median of {points(fills['cagr_gained']['median'], sign=False)} points and "
                         f"runs from {points(fills['cagr_gained']['min'])} to "
                         f"{points(fills['cagr_gained']['max'])}")
    f["fills lost"] = f"at {fills['start_days_where_they_lost']} of the {count} the old fills did worse"
    assert round(100 * fills["cagr_gained_at_the_default_start_day"]) == 2    # "about 2 points"
    assert 0.4 < 100 * fills["cagr_gained"]["median"] < 0.75                    # "about half a point"

    gap = s["training_gap"]
    assert rows["training_gap_only"]["full"] == rows["frozen"]["full"]          # none at the default
    f["gap correlation"] = f"correlate {s['probabilities']['correlation_with_and_without_gap']:.3f}"
    f["gap decisions"] = f"at least one at {gap['start_days_where_a_decision_changes']} of the {count}"
    f["gap change"] = (f"by between {points(gap['cagr_change_without_it']['min'])} and "
                       f"{points(gap['cagr_change_without_it']['max'])} points")
    f["gap picture"] = (f"without the gap the median CAGR is {pct(gap['cagr_without_it']['median'])} "
                        f"and the rules beat QQQ on Sharpe from {gap['beat_qqq_on_sharpe_without_it']} "
                        f"start days")

    # --- 2. start days
    d = s["start_days"]
    f["start cagr"] = (f"between {pct(d['cagr']['min'])} and {pct(d['cagr']['max'])} "
                       f"(median {pct(d['cagr']['median'])})")
    f["start sharpe"] = (f"between {d['sharpe']['min']:.2f} and {d['sharpe']['max']:.2f} "
                         f"(median {d['sharpe']['median']:.2f})")
    f["start rank"] = f"ranks {ordinal(d['rank_of_default_on_sharpe'])} of {d['count']}"
    f["start beats"] = (f"from {d['beat_qqq_on_sharpe']} of the {d['count']} start days and SPY "
                        f"from {d['beat_spy_on_sharpe']}")

    # --- 3. rounding
    j, m = s["numerical_jitter"], s["movement"]
    f["jitter weight"] = f"by up to {100 * j['largest_weight_change']:.0f} percentage points"
    f["jitter cagr"] = (f"Over {j['runs']} such runs the default start day's CAGR ranges from "
                        f"{pct(j['cagr']['min'])} to {pct(j['cagr']['max'])}")
    assert j["largest_probability_change"] == 0 and j["runs_with_a_weight_moved_by_over_5_points"] == j["runs"]
    fallbacks = REBALANCES[REBALANCES.method.isin(["growth_tilt_fallback", "fallback"])]
    assert len(fallbacks) == m["fallback_basket"] == j["fallback_basket_in_the_reference_run"]
    assert (fallbacks.regime == "DEFENSIVE").all()
    f["fallbacks"] = (f"at {m['fallback_basket']} of its {m['rebalances']} rebalances, all of them "
                      f"DEFENSIVE")
    f["fallbacks jitter"] = (f"between {j['fallback_basket']['min']:.0f} and "
                             f"{j['fallback_basket']['max']:.0f} in the nudged runs")
    assert j["runs_above_the_reference_cagr"] == j["runs"]
    f["jitter outlier"] = f"all {j['runs']} nudged runs did better (median {pct(j['cagr']['median'])})"

    # --- 4. what the portfolio does
    f["turnover"] = (f"The median rebalance changes the target weights by "
                     f"{pct(m['median_change_in_target_weights'], 0)}, and {m['below_5_percent']} of "
                     f"{m['compared']} change them by less than 5%")
    f["risk on"] = f"RISK_ON averages {pct(m['by_regime']['RISK_ON']['growth_four'], 0)}"
    defensive = m["by_regime"]["DEFENSIVE"]["rebalances"]
    f["defensive growth"] = (f"In {m['defensive_still_mostly_growth']} of the {defensive} DEFENSIVE "
                             f"rebalances")
    f["defensive bonds"] = f"exceed 30% in {m['defensive_with_bonds_and_gold_over_30']} of the {defensive}"
    freed = s["turnover_penalty_diagnostic"]["0.0"]["defensive_still_mostly_growth"]
    f["defensive without the penalty"] = f"with the penalty removed that happens in {freed} of the {defensive}"
    f["correlation"] = f"correlate {s['correlation_of_daily_returns']['growth_four']:.2f}"
    f["first allocation"] = (f"{pct(rows['first_allocation']['full']['cagr'])} a year against "
                             f"{pct(new['cagr'])} in the table and {pct(j['cagr']['median'])} for the "
                             f"median nudged run")
    p = s["turnover_penalty_diagnostic"]
    f["penalty"] = (f"{pct(p['0.3']['cagr'])} and a Sharpe of {p['0.3']['sharpe']:.2f} with the "
                    f"penalty at 0.3, {pct(p['0.0']['cagr'])} and {p['0.0']['sharpe']:.2f} with none")

    # --- 5. since the freeze
    recent = {k: rows[k]["since_freeze"] for k in ("corrected", "qqq", "spy")}
    f["since return"] = (f"{pct(recent['corrected']['total_return'], sign=True)} against "
                         f"{pct(recent['qqq']['total_return'], sign=True)} for QQQ and "
                         f"{pct(recent['spy']['total_return'], sign=True)} for SPY")
    f["since risk"] = (f"at a volatility of {pct(recent['corrected']['vol'], 0)} against "
                       f"{pct(recent['qqq']['vol'], 0)} and {pct(recent['spy']['vol'], 0)} and a "
                       f"drawdown of {pct(recent['corrected']['max_drawdown'], 0)} against "
                       f"{pct(recent['qqq']['max_drawdown'], 0)} and "
                       f"{pct(recent['spy']['max_drawdown'], 0)}")
    f["since start days"] = (f"between {pct(d['since_freeze']['min'], sign=True)} and "
                             f"{pct(d['since_freeze']['max'], sign=True)}, median "
                             f"{pct(d['since_freeze']['median'], sign=True)}")
    assert d["since_freeze"]["median"] < recent["spy"]["total_return"]      # "which is below SPY"

    # --- the mismatch table
    g = s["rate_shock_guard"]
    assert g["days_it_could_fire"] == 0
    f["guard"] = (f"above zero on all {g['days']:,} days of data "
                  f"(lowest {g['lowest_equity_risk_premium']:.3f})")
    assert round(s["backtest"]["years"]) == 10                              # "about ten years"
    c = s["risk_on_calls"]
    f["calls"] = (f"{c['followed_by_a_higher_spy']} of {c['calls_with_an_outcome']} RISK_ON calls were "
                  f"followed by a higher SPY 21 trading days later ({pct(c['share'], 0)})")
    f["base rate"] = f"the {pct(c['share_of_all_days'], 0)} of all days"
    f["calls across start days"] = (f"from {pct(c['across_start_days']['min'], 0)} to "
                                    f"{pct(c['across_start_days']['max'], 0)} "
                                    f"(median {pct(c['across_start_days']['median'], 0)})")
    e = c["every_day"]
    f["calls every day"] = (f"over all {e['risk_on_days']:,} days the rule says RISK_ON it is "
                            f"{pct(e['share'], 0)}, against {pct(e['share_on_other_days'], 0)} on the "
                            f"other days")
    assert e["share"] <= c["share_of_all_days"]                             # "do not beat the base rate"

    last = REBALANCES.iloc[-1]
    assert last["regime"] == "DEFENSIVE" and last["XLE"] == 0.5 and last["SHY"] == 0.5
    f["two funds"] = f"the rebalance of {day(last['date'])} is half XLE, half SHY"
    return f


def test_readme_table_is_the_results_table():
    for row in table_rows():
        assert row in README, row


def test_readme_sentences_quote_the_results():
    for name, text in facts().items():
        assert text in README, f"{name}: expected the README to say '{text}'"


def test_start_day_summary_is_the_start_day_table():
    d = SUMMARY["start_days"]
    assert len(START_DAYS) == d["count"] == 42
    assert list(START_DAYS.start_offset) == list(range(42))
    assert START_DAYS.cagr.min() == round(d["cagr"]["min"], 6)
    assert START_DAYS.cagr.max() == round(d["cagr"]["max"], 6)
    assert abs(START_DAYS.sharpe.median() - d["sharpe"]["median"]) < 1e-6
    assert (START_DAYS.sharpe > START_DAYS.qqq_sharpe).sum() == d["beat_qqq_on_sharpe"]
    assert (START_DAYS.sharpe > START_DAYS.spy_sharpe).sum() == d["beat_spy_on_sharpe"]
    assert (START_DAYS.sharpe > START_DAYS.sharpe.iloc[0]).sum() + 1 == d["rank_of_default_on_sharpe"]
    # the first row is the corrected default run in the main table
    assert abs(START_DAYS.cagr.iloc[0] - SUMMARY["rows"]["corrected"]["full"]["cagr"]) < 1e-6
    assert abs(START_DAYS.cagr_same_bar_fills.iloc[0] - SUMMARY["rows"]["training_gap_only"]["full"]["cagr"]) < 1e-6
    assert abs(START_DAYS.cagr_without_training_gap.iloc[0]
               - SUMMARY["rows"]["next_bar_fills_only"]["full"]["cagr"]) < 1e-6
    gained = START_DAYS.cagr_same_bar_fills - START_DAYS.cagr
    fills = SUMMARY["same_bar_fills"]
    assert abs(gained.median() - fills["cagr_gained"]["median"]) < 1e-6
    assert (gained < 0).sum() == fills["start_days_where_they_lost"]
    assert (gained > gained.iloc[0]).sum() + 1 == fills["rank_of_default"]
    gap = SUMMARY["training_gap"]
    assert START_DAYS.decisions_differ_without_training_gap.sum() == gap["start_days_where_a_decision_changes"]
    assert (START_DAYS.sharpe_without_training_gap > START_DAYS.qqq_sharpe).sum() == gap["beat_qqq_on_sharpe_without_it"]
    calls = SUMMARY["risk_on_calls"]["across_start_days"]
    assert abs(START_DAYS.risk_on_share.min() - calls["min"]) < 1e-6
    assert abs(START_DAYS.risk_on_share.median() - calls["median"]) < 1e-6


def test_rebalance_table_is_the_run_the_summary_describes():
    assert len(REBALANCES) == SUMMARY["movement"]["rebalances"]
    weights = REBALANCES.drop(columns=["date", "regime", "method"])
    assert ((weights.sum(axis=1) - 1).abs() < 2e-3).all()
    counts = REBALANCES.regime.value_counts().to_dict()
    assert counts == {k: v["rebalances"] for k, v in SUMMARY["movement"]["by_regime"].items()}
    assert list(weights.columns) == SUMMARY["data"]["tickers"]


def test_withdrawn_claims_are_gone_from_the_top_of_the_readme():
    top = README.split("# **📖Regime-Adaptive Mean-Variance Optimization")[0]
    assert "19.5%" not in (ROOT / "app.py").read_text()      # was typed into the app's disclaimer
    assert "docker system prune" not in (ROOT / "run_app.sh").read_text()
    assert "127.0.0.1:8501:8501" in (ROOT / "run_app.sh").read_text()
    # figures the README derives from the code rather than from results/
    import app
    assert 1 / app.StrategyConfig().risk_free_rate == 25     # "25 times its own one-year average"
    assert (0.80 - 0.50) * 2.0 == pytest.approx(0.60)        # the growth penalty reaches 60% at 0.80
    assert "## Where the original write-up does not match the code" in top
    assert "kept as it was written" in top
    assert (ROOT / "results" / "equity.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
