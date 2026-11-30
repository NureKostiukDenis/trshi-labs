from dataclasses import dataclass
from typing import Literal

from src.cli.strategies import StrategyResult


@dataclass(frozen=True)
class HistoryEntry:
    """Single immutable runtime interaction entry (strategy result or system message)."""

    kind: Literal["result", "message"]
    result: StrategyResult | None = None
    message: str = ""


class SessionHistory:
    """Single source of truth for runtime TUI query/response history."""

    def __init__(self) -> None:
        self._entries: list[HistoryEntry] = []

    def append(self, entry: HistoryEntry) -> None:
        self._entries.append(entry)

    def clear(self) -> None:
        self._entries.clear()

    def entries(self) -> tuple[HistoryEntry, ...]:
        return tuple(self._entries)
