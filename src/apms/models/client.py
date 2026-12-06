"""Client profile and Investment Policy Statement (IPS) schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from apms.models.market import AssetClass


class RiskTier(str, Enum):
    """Client risk tolerance classification."""

    CONSERVATIVE = "CONSERVATIVE"
    MODERATE_CONSERVATIVE = "MODERATE_CONSERVATIVE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class IPSConstraints(BaseModel):
    """Hard Investment Policy Statement bounds enforced per client."""

    target_weights: dict[AssetClass, float]
    drift_tolerance: float = Field(gt=0.0, le=0.25)
    max_single_asset_weight: float = Field(gt=0.0, le=1.0)
    min_cash_ratio: float = Field(ge=0.0, lt=1.0)
    max_portfolio_volatility: float = Field(gt=0.0, le=1.0)
    max_asset_risk_rating: int = Field(ge=1, le=5)
    excluded_sectors: list[str] = Field(default_factory=list)
    min_esg_score: int = Field(default=0, ge=0, le=100)
    max_monthly_turnover: float = Field(default=0.50, gt=0.0, le=5.0)
    allow_margin: bool = False
    wash_sale_window_days: int = Field(default=30, ge=0, le=365)


class ClientProfile(BaseModel):
    """Complete client account metadata, liquidity schedule, and IPS."""

    client_id: str
    name: str
    risk_tier: RiskTier
    initial_capital: float = Field(gt=0.0)
    investment_horizon_years: int = Field(ge=1, le=50)
    tax_bracket: float = Field(ge=0.0, le=0.60)
    liquidity_event_days: list[tuple[int, float]] = Field(default_factory=list)
    ips: IPSConstraints
