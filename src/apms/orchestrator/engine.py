"""Multi-agent DAG coordinator running the 504-day simulation across 50 client accounts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from apms.agents.compliance_agent import ComplianceAgent
from apms.agents.execution_agent import ExecutionAgent
from apms.agents.market_agent import MarketAgent, MarketIntelligenceReport
from apms.agents.strategist_agent import StrategistAgent
from apms.agents.suitability_agent import SuitabilityAgent
from apms.config import SimulationConfig
from apms.models.client import ClientProfile
from apms.models.market import Asset, MarketSnapshot
from apms.models.messages import ComplianceAction, ComplianceVerdict
from apms.models.portfolio import OrderSide, PortfolioState, TradeOrder
from apms.reporting.audit_ledger import AuditLedger
from apms.simulation.client_generator import ClientGenerator
from apms.simulation.execution_engine import ExecutionEngine
from apms.simulation.market_generator import MarketGenerator


@dataclass
class SimulationStats:
    """Aggregate execution and compliance counters across the simulation."""

    orders_proposed: int = 0
    orders_approved: int = 0
    orders_clamped: int = 0
    orders_vetoed: int = 0
    orders_executed: int = 0
    rebalance_events: int = 0
    compliance_breaches: int = 0
    unsuitable_trades: int = 0
    breach_details: list[str] = field(default_factory=list)


@dataclass
class SimulationResult:
    """Complete output of an end-to-end APMS simulation run."""

    config: SimulationConfig
    assets: list[Asset]
    snapshots: list[MarketSnapshot]
    clients: list[ClientProfile]
    portfolios: dict[str, PortfolioState]
    daily_nav_history: dict[str, list[float]]
    daily_cashflow_history: dict[str, list[float]]
    stats: SimulationStats
    ledger: AuditLedger
    elapsed_seconds: float


class SimulationOrchestrator:
    """Coordinates Market, Suitability, Strategist, Compliance, and Execution agents."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()

    def run(self) -> SimulationResult:
        """Execute the full multi-day, multi-account simulation and global invariant audit."""
        t0 = time.perf_counter()

        market_gen = MarketGenerator(
            num_days=self.config.num_days,
            seed=self.config.seed,
            start_date=self.config.start_date,
        )
        snapshots = market_gen.generate()
        assets = market_gen.assets
        ticker_to_asset = market_gen.ticker_to_asset

        client_gen = ClientGenerator(
            num_accounts=self.config.num_accounts,
            num_days=self.config.num_days,
            seed=self.config.seed,
        )
        clients = client_gen.generate()

        ledger = AuditLedger()
        market_agent = MarketAgent(
            assets=assets,
            correlation_matrix=market_gen.correlation_matrix,
        )
        suitability_agent = SuitabilityAgent(assets=assets, config=self.config)
        strategist_agent = StrategistAgent(config=self.config)
        compliance_agent = ComplianceAgent(assets=assets, config=self.config)
        execution_engine = ExecutionEngine(config=self.config)
        execution_agent = ExecutionAgent(execution_engine=execution_engine, ledger=ledger)

        stats = SimulationStats()

        # Day 0: Initialize market intelligence and IPS-compliant initial client portfolios
        day0_snapshot = snapshots[0]
        day0_intel = market_agent.process(day0_snapshot)
        ledger.append(
            day_index=0,
            agent_name=market_agent.name,
            event_type="MARKET_SIGNAL",
            payload={
                "date": day0_snapshot.date,
                "regime": day0_intel.regime.value,
                "stress_alert": day0_intel.stress_alert,
            },
        )

        portfolios: dict[str, PortfolioState] = {}
        daily_nav_history: dict[str, list[float]] = {}
        daily_cashflow_history: dict[str, list[float]] = {}
        last_rebalance_days: dict[str, int | None] = {c.client_id: None for c in clients}

        for client in clients:
            pf = ClientGenerator.build_initial_portfolio(
                client=client,
                assets=assets,
                day0_snapshot=day0_snapshot,
                cov_matrix=day0_intel.cov_matrix,
                ticker_index=day0_intel.ticker_index,
            )
            portfolios[client.client_id] = pf
            daily_nav_history[client.client_id] = [pf.nav]
            daily_cashflow_history[client.client_id] = [0.0]

            ledger.append(
                day_index=0,
                client_id=client.client_id,
                agent_name="Orchestrator",
                event_type="PORTFOLIO_INITIALIZED",
                payload={
                    "risk_tier": client.risk_tier.value,
                    "initial_nav": round(pf.nav, 2),
                    "cash": round(pf.cash, 2),
                    "num_positions": len(pf.positions),
                },
            )

        self._audit_end_of_day(
            day_index=0,
            clients=clients,
            portfolios=portfolios,
            stats=stats,
        )

        # Pre-index client liquidity events for O(1) daily lookup
        liquidity_lookup: dict[tuple[str, int], list[float]] = {}
        for client in clients:
            for ev_day, amount in client.liquidity_event_days:
                liquidity_lookup.setdefault((client.client_id, ev_day), []).append(amount)

        # Days 1..N-1: Daily multi-agent decision loop
        for day_idx in range(1, len(snapshots)):
            snapshot = snapshots[day_idx]
            intel = market_agent.process(snapshot)

            if intel.regime_changed or day_idx % 21 == 0:
                ledger.append(
                    day_index=day_idx,
                    agent_name=market_agent.name,
                    event_type="MARKET_SIGNAL",
                    payload={
                        "date": snapshot.date,
                        "regime": intel.regime.value,
                        "regime_changed": intel.regime_changed,
                        "stress_alert": intel.stress_alert,
                    },
                )

            for client in clients:
                pf = portfolios[client.client_id]
                pf.update_market_values(snapshot.prices)
                pf.prune_rolling_turnover(day_idx)

                # 1. Process scheduled cash inflows/outflows cleanly
                day_cf = 0.0
                for amount in liquidity_lookup.get((client.client_id, day_idx), []):
                    if amount >= 0:
                        pf.cash += amount
                        day_cf += amount
                    else:
                        withdrawal = abs(amount)
                        if pf.cash < withdrawal:
                            # Liquidate holdings to cover withdrawal before debiting cash
                            shortfall = withdrawal - pf.cash + client.ips.min_cash_ratio * max(
                                pf.nav - withdrawal, 0.0
                            )
                            liq_orders = strategist_agent.propose_liquidation_for_cash(
                                client=client,
                                portfolio=pf,
                                intel=intel,
                                cash_needed=shortfall,
                            )
                            self._run_order_pipeline(
                                orders=liq_orders,
                                client=client,
                                portfolio=pf,
                                snapshot=snapshot,
                                intel=intel,
                                compliance_agent=compliance_agent,
                                execution_agent=execution_agent,
                                suitability_agent=suitability_agent,
                                ticker_to_asset=ticker_to_asset,
                                ledger=ledger,
                                stats=stats,
                            )
                        actual_debit = min(withdrawal, pf.cash)
                        pf.cash -= actual_debit
                        day_cf -= actual_debit

                    ledger.append(
                        day_index=day_idx,
                        client_id=client.client_id,
                        agent_name="Orchestrator",
                        event_type="CASH_FLOW_APPLIED",
                        payload={
                            "amount": round(amount, 2),
                            "post_cash": round(pf.cash, 2),
                            "post_nav": round(pf.nav, 2),
                        },
                    )

                # 2. Suitability & IPS Drift Evaluation
                suitability = suitability_agent.process(
                    client, pf, intel, last_rebalance_day=last_rebalance_days[client.client_id]
                )

                # 3. Strategist -> Compliance -> Execution
                if suitability.needs_rebalance:
                    stats.rebalance_events += 1
                    last_rebalance_days[client.client_id] = day_idx
                    orders = strategist_agent.process(client, pf, intel, suitability)
                    if orders:
                        self._run_order_pipeline(
                            orders=orders,
                            client=client,
                            portfolio=pf,
                            snapshot=snapshot,
                            intel=intel,
                            compliance_agent=compliance_agent,
                            execution_agent=execution_agent,
                            suitability_agent=suitability_agent,
                            ticker_to_asset=ticker_to_asset,
                            ledger=ledger,
                            stats=stats,
                        )

                daily_nav_history[client.client_id].append(pf.nav)
                daily_cashflow_history[client.client_id].append(day_cf)

            # 4. End-of-Day Global Invariant Audit across all accounts
            self._audit_end_of_day(
                day_index=day_idx,
                clients=clients,
                portfolios=portfolios,
                stats=stats,
            )

        elapsed = time.perf_counter() - t0
        return SimulationResult(
            config=self.config,
            assets=assets,
            snapshots=snapshots,
            clients=clients,
            portfolios=portfolios,
            daily_nav_history=daily_nav_history,
            daily_cashflow_history=daily_cashflow_history,
            stats=stats,
            ledger=ledger,
            elapsed_seconds=elapsed,
        )

    def _run_order_pipeline(
        self,
        orders: list[TradeOrder],
        client: ClientProfile,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        intel: MarketIntelligenceReport,
        compliance_agent: ComplianceAgent,
        execution_agent: ExecutionAgent,
        suitability_agent: SuitabilityAgent,
        ticker_to_asset: dict[str, Asset],
        ledger: AuditLedger,
        stats: SimulationStats,
    ) -> None:
        """Pass each proposed order sequentially through ComplianceAgent and ExecutionAgent."""
        for order in orders:
            stats.orders_proposed += 1
            ledger.append(
                day_index=snapshot.day_index,
                client_id=client.client_id,
                agent_name="StrategistAgent",
                event_type="ORDER_PROPOSED",
                payload={
                    "order_id": order.order_id,
                    "ticker": order.ticker,
                    "side": order.side.value,
                    "quantity": round(order.quantity, 6),
                    "estimated_price": round(order.estimated_price, 4),
                    "reason_code": order.reason_code,
                },
            )

            verdict: ComplianceVerdict = compliance_agent.process(
                order=order,
                client=client,
                portfolio=portfolio,
                snapshot=snapshot,
                cov_matrix=intel.cov_matrix,
                ticker_index=intel.ticker_index,
            )

            if verdict.action == ComplianceAction.APPROVED:
                stats.orders_approved += 1
            elif verdict.action == ComplianceAction.CLAMPED:
                stats.orders_clamped += 1
            else:
                stats.orders_vetoed += 1

            ledger.append(
                day_index=snapshot.day_index,
                client_id=client.client_id,
                agent_name=compliance_agent.name,
                event_type="COMPLIANCE_VERDICT",
                payload={
                    "order_id": verdict.order_id,
                    "action": verdict.action.value,
                    "approved_quantity": round(verdict.approved_quantity, 6),
                    "violations": [v.value for v in verdict.violations],
                    "explanation": verdict.explanation,
                },
            )

            if verdict.action in (ComplianceAction.APPROVED, ComplianceAction.CLAMPED):
                execution_agent.process(
                    order=order,
                    verdict=verdict,
                    portfolio=portfolio,
                    snapshot=snapshot,
                )
                stats.orders_executed += 1

                # Independent post-trade suitability verification
                if order.side == OrderSide.BUY:
                    asset = ticker_to_asset.get(order.ticker)
                    if asset is None or not suitability_agent.is_asset_eligible(asset, client):
                        stats.unsuitable_trades += 1
                        stats.compliance_breaches += 1
                        stats.breach_details.append(
                            f"Day {snapshot.day_index} {client.client_id}: unsuitable BUY {order.ticker}"
                        )

    @staticmethod
    def _audit_end_of_day(
        day_index: int,
        clients: list[ClientProfile],
        portfolios: dict[str, PortfolioState],
        stats: SimulationStats,
    ) -> None:
        """Assert hard post-trade state invariants across every client account."""
        for client in clients:
            pf = portfolios[client.client_id]
            if not client.ips.allow_margin and pf.cash < -1e-6:
                stats.compliance_breaches += 1
                stats.breach_details.append(
                    f"Day {day_index} {client.client_id}: negative cash {pf.cash:.4f}"
                )
            for ticker, pos in pf.positions.items():
                if pos.quantity < -1e-8:
                    stats.compliance_breaches += 1
                    stats.breach_details.append(
                        f"Day {day_index} {client.client_id}: short position {ticker} {pos.quantity:.4f}"
                    )
