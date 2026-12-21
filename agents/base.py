"""Shared types for agents."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AgentResult:
    agent: str
    kind: str                       # "weather" | "news" | "error"
    ok: bool
    text: str                       # markdown answer for the chat
    data: dict[str, Any] | None = None
    error: str | None = None
    fallback_used: bool = False
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
