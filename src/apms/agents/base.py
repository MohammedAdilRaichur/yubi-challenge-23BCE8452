"""Abstract base class for all specialized APMS agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from apms.models.messages import AgentMessage


class BaseAgent(ABC):
    """Common interface for deterministic, typed APMS agents."""

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def process(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the agent's primary decision step."""

    def handle_message(self, message: AgentMessage) -> AgentMessage | None:
        """Optional message-bus hook for asynchronous/envelope-based routing."""
        return None
