"""Execution & Ledger Agent: enforces signed compliance verdicts, executes fills, logs ledger."""

from __future__ import annotations

from apms.agents.base import BaseAgent
from apms.models.market import MarketSnapshot
from apms.models.messages import ComplianceAction, ComplianceVerdict
from apms.models.portfolio import Fill, PortfolioState, TradeOrder
from apms.reporting.audit_ledger import AuditLedger
from apms.simulation.execution_engine import ExecutionEngine


class ExecutionAgent(BaseAgent):
    """Routes compliance-signed orders to ExecutionEngine and records immutable audit entries."""

    def __init__(
        self,
        execution_engine: ExecutionEngine,
        ledger: AuditLedger,
    ) -> None:
        super().__init__(name="ExecutionAgent")
        self.execution_engine = execution_engine
        self.ledger = ledger

    def process(
        self,
        order: TradeOrder,
        verdict: ComplianceVerdict | None,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
    ) -> Fill:
        """Execute a compliance-approved order and append fill metadata to the audit ledger."""
        if verdict is None:
            raise RuntimeError(
                f"Unverified order {order.order_id} reached ExecutionAgent without ComplianceVerdict."
            )
        if verdict.order_id != order.order_id:
            raise RuntimeError(
                f"Verdict order_id {verdict.order_id} mismatches order {order.order_id}."
            )
        if verdict.action not in (ComplianceAction.APPROVED, ComplianceAction.CLAMPED):
            raise RuntimeError(
                f"Compliance-vetoed order {order.order_id} ({verdict.action.value}) "
                "must never reach execution."
            )
        if verdict.approved_quantity <= 0.0:
            raise RuntimeError(
                f"Order {order.order_id} has non-positive approved quantity {verdict.approved_quantity}."
            )

        fill = self.execution_engine.execute_order(
            order=order,
            verdict=verdict,
            portfolio=portfolio,
            snapshot=snapshot,
        )

        self.ledger.append(
            day_index=snapshot.day_index,
            client_id=order.client_id,
            agent_name=self.name,
            event_type="ORDER_FILLED",
            payload={
                "order_id": order.order_id,
                "ticker": order.ticker,
                "side": order.side.value,
                "compliance_action": verdict.action.value,
                "executed_quantity": round(fill.executed_quantity, 6),
                "execution_price": round(fill.execution_price, 6),
                "commission": round(fill.commission, 4),
                "slippage_cost": round(fill.slippage_cost, 4),
                "net_cash_impact": round(fill.net_cash_impact, 4),
            },
        )
        return fill
