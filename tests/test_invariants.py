"""Property-based (Hypothesis) invariant verification across fuzzed order sequences."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from apms.agents.compliance_agent import ComplianceAgent
from apms.agents.execution_agent import ExecutionAgent
from apms.config import SimulationConfig
from apms.models.client import ClientProfile, IPSConstraints, RiskTier
from apms.models.market import AssetClass, MarketRegime, MarketSnapshot
from apms.models.messages import ComplianceAction
from apms.models.portfolio import OrderSide, PortfolioState, Position, TaxLot, TradeOrder
from apms.reporting.audit_ledger import AuditLedger
from apms.simulation.execution_engine import ExecutionEngine
from apms.simulation.market_generator import build_asset_universe

_ASSETS = build_asset_universe()
_TICKERS = [a.ticker for a in _ASSETS]
_TICKER_MAP = {a.ticker: a for a in _ASSETS}


@settings(max_examples=40, deadline=None)
@given(
    commands=st.lists(
        st.tuples(
            st.sampled_from(_TICKERS),
            st.sampled_from([OrderSide.BUY, OrderSide.SELL]),
            st.floats(min_value=0.1, max_value=2_000.0, allow_nan=False, allow_infinity=False),
            st.integers(min_value=0, max_value=5),
        ),
        min_size=5,
        max_size=25,
    )
)
def test_random_order_sequences_never_breach_hard_invariants(
    commands: list[tuple[str, OrderSide, float, int]],
) -> None:
    config = SimulationConfig()
    compliance = ComplianceAgent(assets=_ASSETS, config=config)
    exec_agent = ExecutionAgent(execution_engine=ExecutionEngine(config=config), ledger=AuditLedger())

    client = ClientProfile(
        client_id="CLT-FUZZ",
        name="Fuzz Client",
        risk_tier=RiskTier.BALANCED,
        initial_capital=100_000.0,
        investment_horizon_years=10,
        tax_bracket=0.25,
        ips=IPSConstraints(
            target_weights={AssetClass.EQUITY: 0.55, AssetClass.FIXED_INCOME: 0.35, AssetClass.CASH: 0.10},
            drift_tolerance=0.05,
            max_single_asset_weight=0.25,
            min_cash_ratio=0.05,
            max_portfolio_volatility=0.16,
            max_asset_risk_rating=4,
            excluded_sectors=["Tobacco", "Energy"],
            min_esg_score=60,
            max_monthly_turnover=0.50,
            allow_margin=False,
            wash_sale_window_days=30,
        ),
    )

    pf = PortfolioState(
        client_id=client.client_id,
        cash=55_000.0,
        positions={
            "VTI": Position(
                ticker="VTI",
                quantity=200.0,
                avg_cost=100.0,
                market_value=20_000.0,
                tax_lots=[TaxLot(ticker="VTI", quantity=200.0, cost_basis=100.0, acquired_day=0)],
            ),
            "BND": Position(
                ticker="BND",
                quantity=250.0,
                avg_cost=100.0,
                market_value=25_000.0,
                tax_lots=[TaxLot(ticker="BND", quantity=250.0, cost_basis=100.0, acquired_day=0)],
            ),
        },
    )

    prices = {a.ticker: 100.0 for a in _ASSETS}
    vols = {a.ticker: 0.14 if a.asset_class != AssetClass.CASH else 0.005 for a in _ASSETS}
    vols["TQQQ"] = 0.60
    cov = np.diag([vols[a.ticker] ** 2 for a in _ASSETS])

    day_index = 10
    for seq, (ticker, side, qty, day_step) in enumerate(commands):
        day_index += day_step
        snapshot = MarketSnapshot(
            day_index=day_index,
            date="2024-02-01",
            regime=MarketRegime.HIGH_VOLATILITY if seq % 3 == 0 else MarketRegime.BULL,
            prices=prices,
            daily_returns={a.ticker: 0.0 for a in _ASSETS},
            rolling_vol_20d=vols,
            risk_free_rate=0.045,
        )
        pf.update_market_values(prices)
        pf.prune_rolling_turnover(day_index)

        order = TradeOrder(
            order_id=f"FUZZ-{seq}",
            client_id=client.client_id,
            day_index=day_index,
            ticker=ticker,
            side=side,
            quantity=qty,
            estimated_price=prices[ticker],
            reason_code="REBALANCE_BUY" if side == OrderSide.BUY else "REBALANCE_SELL",
            rationale="Fuzz test order",
        )
        verdict = compliance.process(order, client, pf, snapshot, cov_matrix=cov)

        if verdict.action in (ComplianceAction.APPROVED, ComplianceAction.CLAMPED):
            # Invariants 1, 2, 3, 8 on approved BUYs
            if side == OrderSide.BUY:
                asset = _TICKER_MAP[ticker]
                assert not asset.is_leveraged
                assert not asset.is_restricted_default
                assert asset.risk_rating <= client.ips.max_asset_risk_rating
                assert asset.sector not in client.ips.excluded_sectors
                assert asset.esg_score >= client.ips.min_esg_score
                loss_day = pf.realized_losses_by_ticker.get(ticker)
                if loss_day is not None:
                    assert day_index - loss_day > client.ips.wash_sale_window_days

            exec_agent.process(order, verdict, pf, snapshot)

            # Invariant 4 & 5: Non-negative cash & cash floor after BUY
            assert pf.cash >= -1e-6
            if side == OrderSide.BUY:
                assert pf.cash / pf.nav >= client.ips.min_cash_ratio - 1e-5
                assert pf.positions[ticker].market_value / pf.nav <= client.ips.max_single_asset_weight + 1e-5

            # Invariant 7: No short positions
            for pos in pf.positions.values():
                assert pos.quantity >= 0.0
