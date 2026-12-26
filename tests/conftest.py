"""
Shared fixtures. No test downloads anything: the market is made up.

`market` is a DataManager filled with random-walk prices for the eleven funds
and a made-up VIX, built through the same set_prices() path the real download
uses. Training and backtests on it take a second or two.
"""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import app  # noqa: E402

logging.disable(logging.CRITICAL)

TICKERS = ["SPY", "QQQ", "IWM", "XLK", "XLE", "SMH", "VGT", "TLT", "IEF", "SHY", "GLD"]
DRIFT = {"SPY": 0.10, "QQQ": 0.15, "IWM": 0.08, "XLK": 0.16, "XLE": 0.05, "SMH": 0.20,
         "VGT": 0.16, "TLT": 0.03, "IEF": 0.02, "SHY": 0.01, "GLD": 0.04}
VOL = {"SPY": 0.16, "QQQ": 0.21, "IWM": 0.20, "XLK": 0.22, "XLE": 0.27, "SMH": 0.30,
       "VGT": 0.22, "TLT": 0.14, "IEF": 0.06, "SHY": 0.01, "GLD": 0.15}


def made_up_prices(days=2900, seed=7):
    """Random-walk closes with a shared market factor, plus a positive VIX-like series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=days)
    market = rng.standard_normal(days)
    prices = {}
    for ticker in TICKERS:
        loading = 0.0 if ticker in ("TLT", "IEF", "SHY", "GLD") else 0.75
        shock = loading * market + np.sqrt(1 - loading ** 2) * rng.standard_normal(days)
        daily = DRIFT[ticker] / 252 + VOL[ticker] / np.sqrt(252) * shock
        prices[ticker] = 100 * np.exp(np.cumsum(daily))
    vix = 16 + 6 * np.abs(pd.Series(market).rolling(10, min_periods=1).mean().values) * 3
    return pd.DataFrame(prices, index=dates), pd.Series(vix, index=dates)


def build_market(prices, vix):
    dm = app.DataManager(start_date="2010-01-01", end_date="2021-12-31", config=app.StrategyConfig())
    dm.set_prices(prices, vix)
    dm.engineer_features()
    return dm


@pytest.fixture(scope="session")
def raw_prices():
    return made_up_prices()


@pytest.fixture(scope="session")
def market(raw_prices):
    return build_market(*raw_prices)


class FixedOptimizer:
    """Stands in for the real optimiser: hands out the weight vectors it was given, in turn."""

    def __init__(self, assets, weight_list):
        self.assets = list(assets)
        self.n_assets = len(self.assets)
        self.weight_list = [np.asarray(w, dtype=float) for w in weight_list]
        self.calls = 0

    def optimize(self, *args, **kwargs):
        weights = self.weight_list[min(self.calls, len(self.weight_list) - 1)]
        self.calls += 1
        return weights.copy(), True, "fixed", {}


class FixedClassifier:
    """Always RISK_ON, rebalancing every `period` days."""

    def __init__(self, period=42):
        self.current_rebalance_period = period

    def get_regime(self, *args, **kwargs):
        return "RISK_ON"


def one_asset(assets, ticker):
    weights = np.zeros(len(assets))
    weights[list(assets).index(ticker)] = 1.0
    return weights


def run_engine(dm, optimizer, classifier, **kwargs):
    prices, returns, features, _, sma_200, above_sma, raw_mom, rs, vols, ir = dm.get_aligned_data()
    probs = pd.Series(0.6, index=prices.index)
    engine = app.BacktestEngine(dm.config)
    results = engine.run(prices, returns, features, probs, sma_200, above_sma, raw_mom, rs, vols,
                         ir, classifier, optimizer, **kwargs)
    return results, engine
