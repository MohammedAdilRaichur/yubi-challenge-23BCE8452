"""Simulated order execution engine with slippage, commissions, and FIFO tax-lot accounting."""

from __future__ import annotations

from apms.config import SimulationConfig
from apms.models.market import MarketSnapshot
from apms.models.messages import ComplianceAction, ComplianceVerdict
from apms.models.portfolio import Fill, OrderSide, PortfolioState, Position, TaxLot, TradeOrder


class ExecutionEngine:
    """Applies compliance-verified orders to PortfolioState with realistic frictions."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()

    def execute_order(
        self,
        order: TradeOrder,
        verdict: ComplianceVerdict,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
    ) -> Fill:
        """Execute an APPROVED or CLAMPED order and mutate portfolio state."""
        if verdict.order_id != order.order_id:
            raise RuntimeError(
                f"Verdict order_id {verdict.order_id} does not match order {order.order_id}"
            )
        if verdict.action not in (ComplianceAction.APPROVED, ComplianceAction.CLAMPED):
            raise RuntimeError(
                f"Cannot execute order {order.order_id} with compliance action {verdict.action}"
            )
        qty = verdict.approved_quantity
        if qty <= 0.0:
            raise RuntimeError(f"Cannot execute order {order.order_id} with non-positive qty {qty}")

        market_price = snapshot.prices[order.ticker]
        slippage_rate = self.config.slippage_bps_for_regime(snapshot.regime.value) / 10_000.0
        comm_rate = self.config.commission_bps / 10_000.0

        if order.side == OrderSide.BUY:
            exec_price = market_price * (1.0 + slippage_rate)
            notional = qty * exec_price
            slippage_cost = qty * (exec_price - market_price)
            commission = max(self.config.min_commission, notional * comm_rate)
            total_cost = notional + commission

            if total_cost > portfolio.cash + 1e-6:
                raise RuntimeError(
                    f"Order {order.order_id} would breach non-negative cash: "
                    f"cash={portfolio.cash:.2f}, total_cost={total_cost:.2f}"
                )

            portfolio.cash = max(0.0, portfolio.cash - total_cost)
            new_lot = TaxLot(
                ticker=order.ticker,
                quantity=qty,
                cost_basis=exec_price,
                acquired_day=snapshot.day_index,
            )

            pos = portfolio.positions.get(order.ticker)
            if pos is None:
                portfolio.positions[order.ticker] = Position(
                    ticker=order.ticker,
                    quantity=qty,
                    avg_cost=exec_price,
                    market_value=qty * market_price,
                    tax_lots=[new_lot],
                )
            else:
                if not pos.tax_lots and pos.quantity > 0:
                    pos.tax_lots.append(
                        TaxLot(
                            ticker=order.ticker,
                            quantity=pos.quantity,
                            cost_basis=pos.avg_cost or market_price,
                            acquired_day=max(0, snapshot.day_index - 1),
                        )
                    )
                total_basis = pos.quantity * pos.avg_cost + qty * exec_price
                pos.quantity += qty
                pos.avg_cost = total_basis / pos.quantity
                pos.market_value = pos.quantity * market_price
                pos.tax_lots.append(new_lot)

            portfolio.record_trade_notional(snapshot.day_index, notional)
            return Fill(
                order_id=order.order_id,
                executed_quantity=qty,
                execution_price=exec_price,
                commission=commission,
                slippage_cost=slippage_cost,
                net_cash_impact=-total_cost,
            )

        # SELL side
        pos = portfolio.positions.get(order.ticker)
        if pos is None or qty > pos.quantity + 1e-6:
            held = 0.0 if pos is None else pos.quantity
            raise RuntimeError(
                f"Order {order.order_id} attempts to sell {qty} {order.ticker} with only {held} held"
            )
        qty = min(qty, pos.quantity)

        exec_price = market_price * (1.0 - slippage_rate)
        notional = qty * exec_price
        slippage_cost = qty * (market_price - exec_price)
        commission = max(self.config.min_commission, notional * comm_rate)
        net_proceeds = notional - commission

        # Consume FIFO tax lots to compute realized PnL for wash-sale tracking
        realized_pnl = self._consume_fifo_lots(pos, qty, exec_price)
        if realized_pnl < -1e-6:
            portfolio.realized_losses_by_ticker[order.ticker] = snapshot.day_index

        portfolio.cash += net_proceeds
        remaining_qty = pos.quantity - qty
        if remaining_qty <= 1e-8:
            portfolio.positions.pop(order.ticker, None)
        else:
            pos.quantity = remaining_qty
            if pos.tax_lots:
                lot_qty = sum(l.quantity for l in pos.tax_lots)
                if lot_qty > 0:
                    pos.avg_cost = sum(l.quantity * l.cost_basis for l in pos.tax_lots) / lot_qty
            pos.market_value = remaining_qty * market_price

        portfolio.record_trade_notional(snapshot.day_index, notional)
        return Fill(
            order_id=order.order_id,
            executed_quantity=qty,
            execution_price=exec_price,
            commission=commission,
            slippage_cost=slippage_cost,
            net_cash_impact=net_proceeds,
        )

    @staticmethod
    def _consume_fifo_lots(pos: Position, sell_qty: float, exec_price: float) -> float:
        """Consume tax lots FIFO and return total realized PnL."""
        if not pos.tax_lots:
            basis = pos.avg_cost if pos.avg_cost > 0 else exec_price
            return sell_qty * (exec_price - basis)

        remaining = sell_qty
        realized_pnl = 0.0
        updated_lots: list[TaxLot] = []

        for lot in pos.tax_lots:
            if remaining <= 1e-10:
                updated_lots.append(lot)
                continue
            take = min(lot.quantity, remaining)
            realized_pnl += take * (exec_price - lot.cost_basis)
            leftover = lot.quantity - take
            remaining -= take
            if leftover > 1e-10:
                updated_lots.append(
                    TaxLot(
                        ticker=lot.ticker,
                        quantity=leftover,
                        cost_basis=lot.cost_basis,
                        acquired_day=lot.acquired_day,
                    )
                )

        pos.tax_lots = updated_lots
        return realized_pnl
