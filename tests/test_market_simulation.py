"""Unit tests for deterministic multi-asset market generation and MarketAgent covariance."""

from __future__ import annotations

import numpy as np

from apms.agents.market_agent import MarketAgent
from apms.models.market import MarketRegime
from apms.simulation.market_generator import MarketGenerator


def test_market_generator_is_deterministic() -> None:
    snap_a = MarketGenerator(num_days=120, seed=42).generate()
    snap_b = MarketGenerator(num_days=120, seed=42).generate()
    snap_c = MarketGenerator(num_days=120, seed=99).generate()

    assert len(snap_a) == 120
    assert snap_a[-1].prices == snap_b[-1].prices
    assert snap_a[-1].regime == snap_b[-1].regime
    assert snap_a[-1].prices != snap_c[-1].prices


def test_market_prices_positive_and_all_regimes_present() -> None:
    gen = MarketGenerator(num_days=504, seed=42)
    snapshots = gen.generate()
    assert len(snapshots) == 504

    regimes_seen = {s.regime for s in snapshots}
    assert {
        MarketRegime.BULL,
        MarketRegime.CRASH_SHOCK,
        MarketRegime.RECOVERY,
        MarketRegime.SIDEWAYS,
        MarketRegime.HIGH_VOLATILITY,
    }.issubset(regimes_seen)

    for snap in snapshots:
        for price in snap.prices.values():
            assert price > 0.0
        for vol in snap.rolling_vol_20d.values():
            assert vol > 0.0


def test_correlation_and_daily_covariance_are_valid_spd() -> None:
    gen = MarketGenerator(num_days=90, seed=42)
    snapshots = gen.generate()

    corr = gen.correlation_matrix
    assert corr.shape == (18, 18)
    assert np.allclose(corr, corr.T)
    assert np.all(np.linalg.eigvalsh(corr) > 0.0)

    agent = MarketAgent(assets=gen.assets, correlation_matrix=corr)
    last_report = None
    for snap in snapshots:
        last_report = agent.process(snap)

    assert last_report is not None
    cov = last_report.cov_matrix
    assert cov.shape == (18, 18)
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)


def test_crash_shock_causes_equity_drawdown_and_vol_spike() -> None:
    gen = MarketGenerator(num_days=504, seed=42)
    snapshots = gen.generate()

    crash_days = [s for s in snapshots if s.regime == MarketRegime.CRASH_SHOCK]
    bull_days = [s for s in snapshots if s.regime == MarketRegime.BULL]
    assert len(crash_days) >= 20

    vti_start = crash_days[0].prices["VTI"]
    vti_end = crash_days[-1].prices["VTI"]
    assert vti_end < vti_start

    avg_crash_vol = float(np.mean([s.rolling_vol_20d["VTI"] for s in crash_days]))
    avg_bull_vol = float(np.mean([s.rolling_vol_20d["VTI"] for s in bull_days]))
    assert avg_crash_vol > avg_bull_vol
