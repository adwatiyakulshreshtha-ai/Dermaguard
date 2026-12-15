"""Common agent contract.

Every agent has a ``name`` and a ``role`` and returns a structured,
JSON-serialisable report. The orchestrator reads these reports to decide what
happens next, so agents influence one another rather than just printing labels.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AgentReport:
    agent: str
    summary: str
    reasons: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent(ABC):
    name: str = "agent"
    role: str = ""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r}>"
