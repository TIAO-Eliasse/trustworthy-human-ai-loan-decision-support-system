"""Conversation memory: per-session turn history + active applicant context.

Deliberately a simple in-process dict store, not a durability layer -- this
is the seam a future persistent store (Redis, a database, a Streamlit
session) can replace behind the same handful of methods, without
``conversation.py`` changing at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"


@dataclass
class Turn:
    """One message in a conversation (either the user's or the assistant's)."""

    role: str
    text: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class SessionState:
    """Everything remembered for one conversation session."""

    active_applicant: dict[str, Any] | None = None
    history: list[Turn] = field(default_factory=list)


class ConversationMemory:
    """In-memory, per-session conversation state.

    Args:
        max_turns: Maximum number of turns kept per session (oldest
            dropped first) -- bounds memory growth for long-running sessions.
    """

    def __init__(self, max_turns: int = 20) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._max_turns = max_turns

    def _get_or_create(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState()
        return self._sessions[session_id]

    def set_active_applicant(self, session_id: str, raw_applicant: dict[str, Any]) -> None:
        """Set the applicant record subsequent questions in this session refer to."""
        self._get_or_create(session_id).active_applicant = raw_applicant

    def get_active_applicant(self, session_id: str) -> dict[str, Any] | None:
        """Return the session's active applicant, or ``None`` if never set."""
        return self._get_or_create(session_id).active_applicant

    def append_turn(self, session_id: str, role: str, text: str) -> None:
        """Record one turn, trimming the oldest turns past ``max_turns``."""
        state = self._get_or_create(session_id)
        state.history.append(Turn(role=role, text=text))
        if len(state.history) > self._max_turns:
            state.history = state.history[-self._max_turns :]

    def get_history(self, session_id: str) -> list[Turn]:
        """Return a copy of the session's turn history, oldest first."""
        return list(self._get_or_create(session_id).history)

    def clear(self, session_id: str) -> None:
        """Forget everything about a session."""
        self._sessions.pop(session_id, None)
