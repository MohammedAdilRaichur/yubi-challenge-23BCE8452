"""Global simulation configuration and execution parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable configuration controlling market, client, and execution behavior."""

    num_accounts: int = 50
    num_days: int = 504
    seed: int = 42
    trading_days_per_year: int = 252
    start_date: str = "2024-01-02"
    output_dir: str = "artifacts"

    # Execution cost model (basis points)
    normal_slippage_bps: float = 5.0
    high_vol_slippage_bps: float = 10.0
    crash_slippage_bps: float = 15.0
    commission_bps: float = 1.5
    min_commission: float = 0.0

    # Rebalance & monitoring parameters
    monthly_rebalance_interval: int = 21
    liquidity_lookahead_days: int = 3
    min_trade_notional: float = 100.0
    concentration_buffer: float = 0.005  # Trigger preemptive trim slightly before cap

    # Optional LLM narrative adapter (disabled by default for deterministic execution)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "none").lower())

    def slippage_bps_for_regime(self, regime_name: str) -> float:
        """Return expected slippage in basis points for a given market regime name."""
        if regime_name == "CRASH_SHOCK":
            return self.crash_slippage_bps
        if regime_name == "HIGH_VOLATILITY":
            return self.high_vol_slippage_bps
        return self.normal_slippage_bps

    def max_cost_rate(self, regime_name: str = "CRASH_SHOCK") -> float:
        """Return conservative combined slippage + commission rate as a decimal fraction."""
        return (self.slippage_bps_for_regime(regime_name) + self.commission_bps) / 10_000.0
