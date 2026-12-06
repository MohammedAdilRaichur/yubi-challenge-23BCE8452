"""Portfolio state, positions, tax lots, trade orders, and execution fills."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class OrderSide(str, Enum):
    """Side of a trade order."""

    BUY = "BUY"
    SELL = "SELL"


class TaxLot(BaseModel):
    """Individual FIFO tax lot for cost-basis and loss-harvest tracking."""

    ticker: str
    quantity: float = Field(ge=0.0)
    cost_basis: float = Field(gt=0.0)
    acquired_day: int = Field(ge=0)


class Position(BaseModel):
    """Current holding in a single instrument."""

    ticker: str
    quantity: float = Field(ge=0.0)
    avg_cost: float = Field(ge=0.0)
    market_value: float = Field(ge=0.0)
    tax_lots: list[TaxLot] = Field(default_factory=list)


class PortfolioState(BaseModel):
    """Mutable snapshot of a client's portfolio at a point in time."""

    client_id: str
    cash: float
    positions: dict[str, Position] = Field(default_factory=dict)
    realized_losses_by_ticker: dict[str, int] = Field(default_factory=dict)
    rolling_30d_traded_notional: float = 0.0
    trade_notional_history: list[tuple[int, float]] = Field(default_factory=list)

    @property
    def nav(self) -> float:
        """Total Net Asset Value (cash + sum of all position market values)."""
        return self.cash + sum(pos.market_value for pos in self.positions.values())

    def update_market_values(self, prices: dict[str, float]) -> None:
        """Refresh position market values from latest market prices."""
        for ticker, pos in self.positions.items():
            if ticker in prices:
                pos.market_value = pos.quantity * prices[ticker]

    def record_trade_notional(self, day_index: int, notional: float) -> None:
        """Record an executed trade notional and update rolling 30-day total."""
        self.trade_notional_history.append((day_index, notional))
        self.prune_rolling_turnover(day_index)

    def prune_rolling_turnover(self, current_day: int, window_days: int = 30) -> None:
        """Keep only trades within the trailing 30-day window and recompute total."""
        cutoff = current_day - window_days
        self.trade_notional_history = [
            (d, amt) for d, amt in self.trade_notional_history if d > cutoff
        ]
        self.rolling_30d_traded_notional = sum(amt for _, amt in self.trade_notional_history)


class TradeOrder(BaseModel):
    """Proposed trade order emitted by the Strategist Agent."""

    order_id: str
    client_id: str
    day_index: int = Field(ge=0)
    ticker: str
    side: OrderSide
    quantity: float = Field(gt=0.0)
    estimated_price: float = Field(gt=0.0)
    reason_code: str
    rationale: str


class Fill(BaseModel):
    """Executed trade fill produced by the Execution Engine."""

    order_id: str
    executed_quantity: float = Field(gt=0.0)
    execution_price: float = Field(gt=0.0)
    commission: float = Field(ge=0.0)
    slippage_cost: float = Field(ge=0.0)
    net_cash_impact: float
