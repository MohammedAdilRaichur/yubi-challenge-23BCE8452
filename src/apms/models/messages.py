"""Inter-agent messages, compliance verdicts, violation codes, and audit ledger entries."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ComplianceAction(str, Enum):
    """Decision issued by the Compliance & Risk Gatekeeper Agent."""

    APPROVED = "APPROVED"
    CLAMPED = "CLAMPED"
    VETOED = "VETOED"


class ViolationCode(str, Enum):
    """Canonical compliance/suitability violation identifiers."""

    UNSUITABLE_RISK_RATING = "UNSUITABLE_RISK_RATING"
    EXCLUDED_SECTOR = "EXCLUDED_SECTOR"
    ESG_BELOW_MINIMUM = "ESG_BELOW_MINIMUM"
    CONCENTRATION_LIMIT = "CONCENTRATION_LIMIT"
    CASH_FLOOR_BREACH = "CASH_FLOOR_BREACH"
    SHORT_OR_MARGIN_FORBIDDEN = "SHORT_OR_MARGIN_FORBIDDEN"
    WASH_SALE_RISK = "WASH_SALE_RISK"
    TURNOVER_CAP_EXCEEDED = "TURNOVER_CAP_EXCEEDED"
    VOLATILITY_CAP_EXCEEDED = "VOLATILITY_CAP_EXCEEDED"
    INSUFFICIENT_HOLDINGS = "INSUFFICIENT_HOLDINGS"


class ComplianceVerdict(BaseModel):
    """Signed compliance decision authorizing or blocking an order."""

    order_id: str
    action: ComplianceAction
    approved_quantity: float = Field(ge=0.0)
    violations: list[ViolationCode] = Field(default_factory=list)
    explanation: str


class AgentMessage(BaseModel):
    """Typed message envelope passed between agents via the orchestrator."""

    sender: str
    recipient: str
    day_index: int = Field(ge=0)
    client_id: str | None = None
    message_type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class AuditEntry(BaseModel):
    """Immutable SHA-256 hash-chained audit record."""

    seq_id: int = Field(ge=0)
    day_index: int = Field(ge=0)
    client_id: str | None = None
    agent_name: str
    event_type: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
