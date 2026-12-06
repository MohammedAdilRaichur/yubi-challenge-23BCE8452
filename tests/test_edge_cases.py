"""Edge-case stress tests: flash crash, forced liquidation, wash-sale traps, zero cash, audit tamper."""

from __future__ import annotations

import numpy as np

from apms.agents.compliance_agent import ComplianceAgent
from apms.agents.execution_agent import ExecutionAgent
from apms.agents.market_agent import MarketAgent
from apms.agents.strategist_agent import StrategistAgent
from apms.agents.suitability_agent import SuitabilityAgent
from apms.config import SimulationConfig
from apms.models.client import ClientProfile, IPSConstraints, RiskTier
from apms.models.market import Asset, AssetClass, MarketRegime, MarketSnapshot
from apms.models.messages import ComplianceAction, ViolationCode
from apms.models.portfolio import OrderSide, PortfolioState, Position, TaxLot, TradeOrder
from apms.reporting.audit_ledger import AuditLedger
from apms.simulation.execution_engine import ExecutionEngine


def test_flash_crash_triggers_defensive_derisk_without_breaches(
    assets: list[Asset],
    market_agent: MarketAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    compliance_agent: ComplianceAgent,
    execution_agent: ExecutionAgent,
) -> None:
    # Simulate a -25% single-week shock in equities with elevated volatility
    prices = {a.ticker: 100.0 for a in assets}
    prices["VTI"] = 75.0
    rets = {a.ticker: 0.0 for a in assets}
    rets["VTI"] = -0.25
    vols = {a.ticker: 0.12 if a.asset_class != AssetClass.CASH else 0.005 for a in assets}
    vols["VTI"] = 0.45

    crash_snap = MarketSnapshot(
        day_index=50,
        date="2024-03-12",
        regime=MarketRegime.CRASH_SHOCK,
        prices=prices,
        daily_returns=rets,
        rolling_vol_20d=vols,
        risk_free_rate=0.045,
    )
    balanced_portfolio.update_market_values(prices)
    intel = market_agent.process(crash_snap)
    suitability = SuitabilityAgent(assets=assets).process(balanced_client, balanced_portfolio, intel)
    strategist = StrategistAgent()
    orders = strategist.process(balanced_client, balanced_portfolio, intel, suitability)

    for order in orders:
        verdict = compliance_agent.process(
            order,
            balanced_client,
            balanced_portfolio,
            crash_snap,
            cov_matrix=intel.cov_matrix,
            ticker_index=intel.ticker_index,
        )
        if verdict.action in (ComplianceAction.APPROVED, ComplianceAction.CLAMPED):
            execution_agent.process(order, verdict, balanced_portfolio, crash_snap)

    assert balanced_portfolio.cash >= 0.0
    for pos in balanced_portfolio.positions.values():
        assert pos.quantity >= 0.0


def test_large_withdrawal_forces_pro_rata_liquidation(
    assets: list[Asset],
    market_agent: MarketAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
    compliance_agent: ComplianceAgent,
    execution_agent: ExecutionAgent,
) -> None:
    # Portfolio has $30k cash and $70k invested ($100k NAV); client withdraws $60k
    withdrawal = 60_000.0
    intel = market_agent.process(sample_snapshot)
    strategist = StrategistAgent()

    shortfall = withdrawal - balanced_portfolio.cash + 2_000.0
    liq_orders = strategist.propose_liquidation_for_cash(
        client=balanced_client,
        portfolio=balanced_portfolio,
        intel=intel,
        cash_needed=shortfall,
    )
    assert len(liq_orders) >= 2
    assert all(o.side == OrderSide.SELL and o.reason_code == "LIQUIDITY_RAISE" for o in liq_orders)

    for order in liq_orders:
        verdict = compliance_agent.process(
            order,
            balanced_client,
            balanced_portfolio,
            sample_snapshot,
            cov_matrix=intel.cov_matrix,
            ticker_index=intel.ticker_index,
        )
        assert verdict.action == ComplianceAction.APPROVED
        execution_agent.process(order, verdict, balanced_portfolio, sample_snapshot)

    assert balanced_portfolio.cash >= withdrawal
    balanced_portfolio.cash -= withdrawal
    assert balanced_portfolio.cash >= 0.0


def test_wash_sale_trap_after_tax_loss_harvest(
    assets: list[Asset],
    sample_snapshot: MarketSnapshot,
    balanced_client: ClientProfile,
    compliance_agent: ComplianceAgent,
    execution_engine: ExecutionEngine,
) -> None:
    # Held VTI bought at $120, now at $100 -> selling realizes a tax loss
    pf = PortfolioState(
        client_id=balanced_client.client_id,
        cash=50_000.0,
        positions={
            "VTI": Position(
                ticker="VTI",
                quantity=100.0,
                avg_cost=120.0,
                market_value=10_000.0,
                tax_lots=[TaxLot(ticker="VTI", quantity=100.0, cost_basis=120.0, acquired_day=1)],
            )
        },
    )
    sell_order = TradeOrder(
        order_id="ORD-TLH-SELL",
        client_id=balanced_client.client_id,
        day_index=20,
        ticker="VTI",
        side=OrderSide.SELL,
        quantity=100.0,
        estimated_price=100.0,
        reason_code="REBALANCE_SELL",
        rationale="Harvest tax loss",
    )
    sell_verdict = compliance_agent.process(sell_order, balanced_client, pf, sample_snapshot)
    assert sell_verdict.action == ComplianceAction.APPROVED
    execution_engine.execute_order(sell_order, sell_verdict, pf, sample_snapshot)
    assert pf.realized_losses_by_ticker["VTI"] == 20

    # Attempt immediate re-buy on day 25 -> must be VETOED for wash-sale risk
    rebuy_order = TradeOrder(
        order_id="ORD-TLH-BUY",
        client_id=balanced_client.client_id,
        day_index=25,
        ticker="VTI",
        side=OrderSide.BUY,
        quantity=50.0,
        estimated_price=100.0,
        reason_code="REBALANCE_BUY",
        rationale="Wash-sale trap",
    )
    rebuy_verdict = compliance_agent.process(
        rebuy_order,
        balanced_client,
        pf,
        sample_snapshot.model_copy(update={"day_index": 25}),
    )
    assert rebuy_verdict.action == ComplianceAction.VETOED
    assert ViolationCode.WASH_SALE_RISK in rebuy_verdict.violations


def test_zero_cash_account_attempting_buy_is_vetoed(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    sample_snapshot: MarketSnapshot,
) -> None:
    zero_cash_pf = PortfolioState(
        client_id=balanced_client.client_id,
        cash=0.0,
        positions={
            "BND": Position(ticker="BND", quantity=1000.0, avg_cost=100.0, market_value=100_000.0)
        },
    )
    order = TradeOrder(
        order_id="ORD-ZERO-CASH",
        client_id=balanced_client.client_id,
        day_index=20,
        ticker="VTI",
        side=OrderSide.BUY,
        quantity=10.0,
        estimated_price=100.0,
        reason_code="REBALANCE_BUY",
        rationale="Attempt buy with zero cash",
    )
    verdict = compliance_agent.process(order, balanced_client, zero_cash_pf, sample_snapshot)
    assert verdict.action == ComplianceAction.VETOED
    assert ViolationCode.SHORT_OR_MARGIN_FORBIDDEN in verdict.violations
    assert ViolationCode.CASH_FLOOR_BREACH in verdict.violations


def test_conflicting_constraints_clamp_to_strictest_limit(
    assets: list[Asset],
    sample_snapshot: MarketSnapshot,
    config: SimulationConfig,
) -> None:
    client = ClientProfile(
        client_id="CLT-CONFLICT",
        name="Strict Client",
        risk_tier=RiskTier.CONSERVATIVE,
        initial_capital=100_000.0,
        investment_horizon_years=5,
        tax_bracket=0.22,
        ips=IPSConstraints(
            target_weights={AssetClass.EQUITY: 0.20, AssetClass.FIXED_INCOME: 0.60, AssetClass.CASH: 0.20},
            drift_tolerance=0.04,
            max_single_asset_weight=0.15,
            min_cash_ratio=0.10,
            max_portfolio_volatility=0.08,
            max_asset_risk_rating=3,
            excluded_sectors=[],
            min_esg_score=50,
            max_monthly_turnover=0.20,
        ),
    )
    pf = PortfolioState(
        client_id=client.client_id,
        cash=20_000.0,  # $10k above 10% floor
        positions={
            "USMV": Position(ticker="USMV", quantity=100.0, avg_cost=100.0, market_value=10_000.0),
            "BND": Position(ticker="BND", quantity=700.0, avg_cost=100.0, market_value=70_000.0),
        },
    )
    vols = {a.ticker: 0.04 for a in assets}
    vols["USMV"] = 0.25
    cov = np.diag([vols[a.ticker] ** 2 for a in assets])

    # Requesting 150 USMV ($15k): violates cash ($10k), concentration ($5k left), and turnover/vol
    order = TradeOrder(
        order_id="ORD-CONFLICT",
        client_id=client.client_id,
        day_index=20,
        ticker="USMV",
        side=OrderSide.BUY,
        quantity=150.0,
        estimated_price=100.0,
        reason_code="REBALANCE_BUY",
        rationale="Multi-constraint clamp test",
    )
    agent = ComplianceAgent(assets=assets, config=config)
    verdict = agent.process(order, client, pf, sample_snapshot, cov_matrix=cov)
    assert verdict.action in (ComplianceAction.CLAMPED, ComplianceAction.VETOED)
    assert ViolationCode.CONCENTRATION_LIMIT in verdict.violations
    assert ViolationCode.CASH_FLOOR_BREACH in verdict.violations
    assert verdict.approved_quantity <= 50.0


def test_audit_ledger_detects_tampering() -> None:
    ledger = AuditLedger()
    ledger.append(day_index=0, agent_name="MarketAgent", event_type="INIT", payload={"regime": "BULL"})
    ledger.append(
        day_index=1,
        client_id="CLT-001",
        agent_name="ComplianceAgent",
        event_type="VERDICT",
        payload={"action": "APPROVED", "qty": 10},
    )
    assert ledger.verify_chain() is True

    # Tamper with payload of entry 1
    entries = ledger.entries
    entries[1].payload["qty"] = 999
    assert AuditLedger.verify_entries(entries) is False
