from __future__ import annotations

from loan_ai.assistant.memory import ROLE_ASSISTANT, ROLE_USER, ConversationMemory


def test_active_applicant_defaults_to_none() -> None:
    memory = ConversationMemory()

    assert memory.get_active_applicant("s1") is None


def test_set_and_get_active_applicant() -> None:
    memory = ConversationMemory()
    applicant = {"income_annum": 5_000_000}

    memory.set_active_applicant("s1", applicant)

    assert memory.get_active_applicant("s1") == applicant


def test_sessions_are_isolated() -> None:
    memory = ConversationMemory()
    memory.set_active_applicant("s1", {"a": 1})

    assert memory.get_active_applicant("s2") is None


def test_append_turn_and_get_history_order() -> None:
    memory = ConversationMemory()

    memory.append_turn("s1", ROLE_USER, "hello")
    memory.append_turn("s1", ROLE_ASSISTANT, "hi there")

    history = memory.get_history("s1")
    assert [t.role for t in history] == [ROLE_USER, ROLE_ASSISTANT]
    assert [t.text for t in history] == ["hello", "hi there"]


def test_history_trims_to_max_turns() -> None:
    memory = ConversationMemory(max_turns=3)

    for i in range(5):
        memory.append_turn("s1", ROLE_USER, f"turn {i}")

    history = memory.get_history("s1")
    assert len(history) == 3
    assert [t.text for t in history] == ["turn 2", "turn 3", "turn 4"]


def test_clear_removes_session() -> None:
    memory = ConversationMemory()
    memory.set_active_applicant("s1", {"a": 1})
    memory.append_turn("s1", ROLE_USER, "hi")

    memory.clear("s1")

    assert memory.get_active_applicant("s1") is None
    assert memory.get_history("s1") == []
