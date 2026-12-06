"""Shared pytest fixtures for APMS unit, edge-case, invariant, and integration tests."""

from __future__ import annotations

import numpy as np
import pytest

from apms.agents.compliance_agent import ComplianceAgent
from apms.agents.execution_agent import ExecutionAgent
from apms.agents.market_agent import MarketAgent
from apms.config import SimulationConfig
from apms.models.client import ClientProfile, IPSConstraints, RiskTier
from apms.models.market import Asset, AssetClass, MarketRegime, MarketSnapshot
from apms.models.portfolio import PortfolioState, Position, TaxLot
from apms.reporting.audit_ledger import AuditLedger
from apms.simulation.execution_engine import ExecutionEngine
from apms.simulation.market_generator import MarketGenerator, build_asset_universe


@pytest.fixture(scope="session")
def assets() -> list[Asset]:
    return build_asset_universe()


@pytest.fixture(scope="session")
def market_snapshots() -> list[MarketSnapshot]:
    return MarketGenerator(num_days=90, seed=42).generate()


@pytest.fixture
def config() -> SimulationConfig:
    return SimulationConfig()


@pytest.fixture
def sample_snapshot(assets: list[Asset]) -> MarketSnapshot:
    prices = {a.ticker: 100.0 for a in assets}
    returns = {a.ticker: 0.0 for a in assets}
    vols = {a.ticker: 0.15 if a.asset_class != AssetClass.CASH else 0.005 for a in assets}
    vols["TQQQ"] = 0.60
    vols["IEF"] = 0.06
    vols["BND"] = 0.05
    return MarketSnapshot(
        day_index=20,
        date="2024-01-30",
        regime=MarketRegime.BULL,
        prices=prices,
        daily_returns=returns,
        rolling_vol_20d=vols,
        risk_free_rate=0.045,
    )


@pytest.fixture
def balanced_client() -> ClientProfile:
    return ClientProfile(
        client_id="CLT-TEST",
        name="Test Client",
        risk_tier=RiskTier.BALANCED,
        initial_capital=100_000.0,
        investment_horizon_years=10,
        tax_bracket=0.24,
        liquidity_event_days=[],
        ips=IPSConstraints(
            target_weights={
                AssetClass.EQUITY: 0.55,
                AssetClass.FIXED_INCOME: 0.35,
                AssetClass.CASH: 0.10,
            },
            drift_tolerance=0.05,
            max_single_asset_weight=0.25,
            min_cash_ratio=0.05,
            max_portfolio_volatility=0.15,
            max_asset_risk_rating=4,
            excluded_sectors=["Tobacco", "Energy"],
            min_esg_score=60,
            max_monthly_turnover=0.50,
            allow_margin=False,
            wash_sale_window_days=30,
        ),
    )


@pytest.fixture
def balanced_portfolio() -> PortfolioState:
    return PortfolioState(
        client_id="CLT-TEST",
        cash=30_000.0,
        positions={
            "VTI": Position(
                ticker="VTI",
                quantity=200.0,
                avg_cost=95.0,
                market_value=20_000.0,
                tax_lots=[TaxLot(ticker="VTI", quantity=200.0, cost_basis=95.0, acquired_day=0)],
            ),
            "BND": Position(
                ticker="BND",
                quantity=300.0,
                avg_cost=100.0,
                market_value=30_000.0,
                tax_lots=[TaxLot(ticker="BND", quantity=300.0, cost_basis=100.0, acquired_day=0)],
            ),
            "IEF": Position(
                ticker="IEF",
                quantity=200.0,
                avg_cost=100.0,
                market_value=20_000.0,
                tax_lots=[TaxLot(ticker="IEF", quantity=200.0, cost_basis=100.0, acquired_day=0)],
            ),
        },
    )


@pytest.fixture
def compliance_agent(assets: list[Asset], config: SimulationConfig) -> ComplianceAgent:
    return ComplianceAgent(assets=assets, config=config)


@pytest.fixture
def execution_engine(config: SimulationConfig) -> ExecutionEngine:
    return ExecutionEngine(config=config)


@pytest.fixture
def execution_agent(execution_engine: ExecutionEngine) -> ExecutionAgent:
    return ExecutionAgent(execution_engine=execution_engine, ledger=AuditLedger())


@pytest.fixture
def market_agent(assets: list[Asset]) -> MarketAgent:
    gen = MarketGenerator(num_days=10, seed=42)
    return MarketAgent(assets=assets, correlation_matrix=gen.correlation_matrix)


@pytest.fixture
def diag_cov(assets: list[Asset]) -> np.ndarray:
    vols = np.array([0.15 if a.asset_class != AssetClass.CASH else 0.005 for a in assets])
    return np.diag(vols**2)
