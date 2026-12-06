"""Unit tests for all 10 hard ComplianceAgent invariants and ExecutionAgent gatekeeping."""

from __future__ import annotations

import numpy as np
import pytest

from apms.agents.compliance_agent import ComplianceAgent
from apms.agents.execution_agent import ExecutionAgent
from apms.models.client import ClientProfile
from apms.models.market import Asset, MarketSnapshot
from apms.models.messages import ComplianceAction, ComplianceVerdict, ViolationCode
from apms.models.portfolio import OrderSide, PortfolioState, Position, TradeOrder


def _make_order(
    ticker: str,
    side: OrderSide,
    qty: float,
    day_index: int = 20,
    reason_code: str = "REBALANCE_BUY",
    order_id: str = "ORD-TEST-1",
) -> TradeOrder:
    return TradeOrder(
        order_id=order_id,
        client_id="CLT-TEST",
        day_index=day_index,
        ticker=ticker,
        side=side,
        quantity=qty,
        estimated_price=100.0,
        reason_code=reason_code,
        rationale="Unit test order",
    )


def test_invariant_1_unsuitable_risk_and_leveraged_veto(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # EEM has risk_rating=5 > max_asset_risk_rating=4
    verdict_eem = compliance_agent.process(
        _make_order("EEM", OrderSide.BUY, 10.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict_eem.action == ComplianceAction.VETOED
    assert ViolationCode.UNSUITABLE_RISK_RATING in verdict_eem.violations

    # TQQQ is leveraged and restricted
    verdict_tqqq = compliance_agent.process(
        _make_order("TQQQ", OrderSide.BUY, 10.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict_tqqq.action == ComplianceAction.VETOED
    assert ViolationCode.UNSUITABLE_RISK_RATING in verdict_tqqq.violations


def test_invariant_2_excluded_sector_veto(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # XLE is Energy (excluded) and ESG=35 (< 60)
    verdict = compliance_agent.process(
        _make_order("XLE", OrderSide.BUY, 10.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.VETOED
    assert ViolationCode.EXCLUDED_SECTOR in verdict.violations
    assert ViolationCode.ESG_BELOW_MINIMUM in verdict.violations


def test_invariant_3_esg_below_minimum_veto(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # HYG is High Yield Credit (not excluded sector) with ESG=48 < min_esg_score=60
    verdict = compliance_agent.process(
        _make_order("HYG", OrderSide.BUY, 10.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.VETOED
    assert ViolationCode.ESG_BELOW_MINIMUM in verdict.violations


def test_invariant_4_and_5_margin_forbidden_and_cash_floor_clamp_veto(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # Portfolio NAV = 100k, cash = 30k, min_cash_ratio = 5% ($5k), max_single_asset_weight = 25%
    # Requesting 400 XLV ($40k) exceeds both cash ($30k) and concentration ($25k) -> clamped!
    verdict = compliance_agent.process(
        _make_order("XLV", OrderSide.BUY, 400.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.CLAMPED
    assert ViolationCode.SHORT_OR_MARGIN_FORBIDDEN in verdict.violations
    assert ViolationCode.CASH_FLOOR_BREACH in verdict.violations
    assert 0.0 < verdict.approved_quantity <= 250.0

    # If cash is already below floor ($3k < $5k), BUY is vetoed
    low_cash_pf = balanced_portfolio.model_copy(update={"cash": 3_000.0})
    verdict_low = compliance_agent.process(
        _make_order("XLV", OrderSide.BUY, 20.0),
        balanced_client,
        low_cash_pf,
        sample_snapshot,
    )
    assert verdict_low.action == ComplianceAction.VETOED
    assert ViolationCode.CASH_FLOOR_BREACH in verdict_low.violations


def test_invariant_6_concentration_limit_clamp_and_veto(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # VTI is already $20k (20% of $100k NAV). Cap is 25% ($25k). Buying 100 ($10k) clamps to ~50 shares.
    verdict = compliance_agent.process(
        _make_order("VTI", OrderSide.BUY, 100.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.CLAMPED
    assert ViolationCode.CONCENTRATION_LIMIT in verdict.violations
    assert 49.0 <= verdict.approved_quantity <= 50.0

    # BND is already $30k (30% > 25% cap): any BUY must be vetoed
    verdict_bnd = compliance_agent.process(
        _make_order("BND", OrderSide.BUY, 10.0),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict_bnd.action == ComplianceAction.VETOED
    assert ViolationCode.CONCENTRATION_LIMIT in verdict_bnd.violations


def test_invariant_7_no_short_selling(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # Held VTI = 200; requesting SELL 250 -> VETOED with INSUFFICIENT_HOLDINGS
    verdict = compliance_agent.process(
        _make_order("VTI", OrderSide.SELL, 250.0, reason_code="REBALANCE_SELL"),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.VETOED
    assert ViolationCode.INSUFFICIENT_HOLDINGS in verdict.violations

    # Selling unheld ticker XLV -> VETOED
    verdict_unheld = compliance_agent.process(
        _make_order("XLV", OrderSide.SELL, 5.0, reason_code="REBALANCE_SELL"),
        balanced_client,
        balanced_portfolio,
        sample_snapshot,
    )
    assert verdict_unheld.action == ComplianceAction.VETOED
    assert ViolationCode.INSUFFICIENT_HOLDINGS in verdict_unheld.violations


def test_invariant_8_wash_sale_prevention(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    pf = balanced_portfolio.model_copy(update={"realized_losses_by_ticker": {"XLV": 5}})

    # Day 20 is 15 days after loss on day 5 (<= 30 day window) -> VETOED
    verdict_blocked = compliance_agent.process(
        _make_order("XLV", OrderSide.BUY, 20.0, day_index=20),
        balanced_client,
        pf,
        sample_snapshot.model_copy(update={"day_index": 20}),
    )
    assert verdict_blocked.action == ComplianceAction.VETOED
    assert ViolationCode.WASH_SALE_RISK in verdict_blocked.violations

    # Day 36 is 31 days after loss (> 30 day window) -> APPROVED
    verdict_ok = compliance_agent.process(
        _make_order("XLV", OrderSide.BUY, 20.0, day_index=36),
        balanced_client,
        pf,
        sample_snapshot.model_copy(update={"day_index": 36}),
    )
    assert verdict_ok.action == ComplianceAction.APPROVED


def test_invariant_9_turnover_cap_and_mandatory_sell_exemption(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    # Max monthly turnover = 50% of $100k = $50k. Already traded $45k -> $5k budget left.
    pf = balanced_portfolio.model_copy(update={"rolling_30d_traded_notional": 45_000.0})

    # Discretionary BUY of 100 XLV ($10k) clamped to ~$5k (~50 shares)
    verdict = compliance_agent.process(
        _make_order("XLV", OrderSide.BUY, 100.0, reason_code="REBALANCE_BUY"),
        balanced_client,
        pf,
        sample_snapshot,
    )
    assert verdict.action == ComplianceAction.CLAMPED
    assert ViolationCode.TURNOVER_CAP_EXCEEDED in verdict.violations
    assert verdict.approved_quantity <= 50.0

    # Mandatory liquidity-raising SELL is EXEMPT from turnover cap
    verdict_exempt = compliance_agent.process(
        _make_order("BND", OrderSide.SELL, 100.0, reason_code="LIQUIDITY_RAISE"),
        balanced_client,
        pf,
        sample_snapshot,
    )
    assert verdict_exempt.action == ComplianceAction.APPROVED
    assert verdict_exempt.approved_quantity == 100.0


def test_invariant_10_volatility_ceiling_blocks_risk_increase_allows_derisk(
    compliance_agent: ComplianceAgent,
    balanced_client: ClientProfile,
    sample_snapshot: MarketSnapshot,
    assets: list[Asset],
) -> None:
    # Tight vol cap = 0.08; high equity vol = 0.35 for QQQ
    tight_client = balanced_client.model_copy(
        update={
            "ips": balanced_client.ips.model_copy(
                update={"max_portfolio_volatility": 0.08, "max_single_asset_weight": 0.50}
            )
        }
    )
    vols = {a.ticker: 0.05 for a in assets}
    vols["QQQ"] = 0.35
    snap = sample_snapshot.model_copy(update={"rolling_vol_20d": vols})
    cov = np.diag([vols[a.ticker] ** 2 for a in assets])

    # Portfolio already near vol cap with 22% QQQ and 78% cash -> buying more QQQ exceeds 8% vol
    pf = PortfolioState(
        client_id=tight_client.client_id,
        cash=78_000.0,
        positions={
            "QQQ": Position(ticker="QQQ", quantity=220.0, avg_cost=100.0, market_value=22_000.0)
        },
    )
    verdict = compliance_agent.process(
        _make_order("QQQ", OrderSide.BUY, 150.0),
        tight_client,
        pf,
        snap,
        cov_matrix=cov,
    )
    assert verdict.action in (ComplianceAction.CLAMPED, ComplianceAction.VETOED)
    assert ViolationCode.VOLATILITY_CAP_EXCEEDED in verdict.violations

    # Risk-REDUCING sell of QQQ when vol > 0.08 must be APPROVED
    over_vol_pf = PortfolioState(
        client_id=tight_client.client_id,
        cash=60_000.0,
        positions={
            "QQQ": Position(ticker="QQQ", quantity=400.0, avg_cost=100.0, market_value=40_000.0)
        },
    )
    verdict_sell = compliance_agent.process(
        _make_order("QQQ", OrderSide.SELL, 200.0, reason_code="VOLATILITY_DERISK"),
        tight_client,
        over_vol_pf,
        snap,
        cov_matrix=cov,
    )
    assert verdict_sell.action == ComplianceAction.APPROVED


def test_execution_agent_rejects_unverified_or_vetoed_orders(
    execution_agent: ExecutionAgent,
    balanced_portfolio: PortfolioState,
    sample_snapshot: MarketSnapshot,
) -> None:
    order = _make_order("VTI", OrderSide.BUY, 10.0)

    with pytest.raises(RuntimeError, match="without ComplianceVerdict"):
        execution_agent.process(order, None, balanced_portfolio, sample_snapshot)

    vetoed = ComplianceVerdict(
        order_id=order.order_id,
        action=ComplianceAction.VETOED,
        approved_quantity=0.0,
        violations=[ViolationCode.ESG_BELOW_MINIMUM],
        explanation="Blocked",
    )
    with pytest.raises(RuntimeError, match="must never reach execution"):
        execution_agent.process(order, vetoed, balanced_portfolio, sample_snapshot)
