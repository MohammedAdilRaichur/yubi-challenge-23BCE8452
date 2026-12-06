"""Market, asset, and regime Pydantic schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class AssetClass(str, Enum):
    """High-level asset classification used in IPS target allocations."""

    EQUITY = "EQUITY"
    FIXED_INCOME = "FIXED_INCOME"
    COMMODITY = "COMMODITY"
    ALTERNATIVE = "ALTERNATIVE"
    CASH = "CASH"


class MarketRegime(str, Enum):
    """Macro market regimes simulated across the 504-day horizon."""

    BULL = "BULL"
    SIDEWAYS = "SIDEWAYS"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    CRASH_SHOCK = "CRASH_SHOCK"
    RECOVERY = "RECOVERY"


class Asset(BaseModel):
    """Investable financial instrument metadata and suitability attributes."""

    ticker: str
    name: str
    asset_class: AssetClass
    sector: str
    esg_score: int = Field(ge=0, le=100)
    risk_rating: int = Field(ge=1, le=5)
    expense_ratio: float = Field(ge=0.0, le=0.05)
    is_leveraged: bool = False
    is_restricted_default: bool = False


class MarketSnapshot(BaseModel):
    """Daily market state broadcast to all agents."""

    day_index: int = Field(ge=0)
    date: str
    regime: MarketRegime
    prices: dict[str, float]
    daily_returns: dict[str, float]
    rolling_vol_20d: dict[str, float]
    risk_free_rate: float = Field(ge=0.0)
