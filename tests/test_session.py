"""Comprehensive tests for src/session.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import src.session as session_module
from src.session import Session


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def patched_data_dir(tmp_path, monkeypatch):
    """Redirect DATA_DIR to a temporary directory for every test."""
    monkeypatch.setattr("src.session.DATA_DIR", tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# 1. test_create_new_session
# ---------------------------------------------------------------------------

def test_create_new_session(patched_data_dir):
    """create_new saves a JSON file with all expected top-level fields."""
    session = Session.create_new("MyProject")

    # The session file must exist on disk
    session_files = list(patched_data_dir.glob("session_*.json"))
    assert len(session_files) == 1

    data = json.loads(session_files[0].read_text(encoding="utf-8"))

    assert data["session_id"] == session.session_id
    assert data["project_name"] == "MyProject"
    assert "created_at" in data
    assert "last_active" in data
    assert isinstance(data["conversation_history"], list)
    assert len(data["conversation_history"]) == 0
    assert "knowledge_tree" in data


# ---------------------------------------------------------------------------
# 2. test_add_message_persists
# ---------------------------------------------------------------------------

def test_add_message_persists(patched_data_dir):
    """add_message writes to disk immediately; a fresh load sees the message."""
    session = Session.create_new("PersistTest")
    session.add_message("user", "Hello, world!")

    reloaded = Session.load(session.session_id)
    assert len(reloaded.conversation_history) == 1
    assert reloaded.conversation_history[0]["role"] == "user"
    assert reloaded.conversation_history[0]["content"] == "Hello, world!"
    assert "timestamp" in reloaded.conversation_history[0]


# ---------------------------------------------------------------------------
# 3. test_get_llm_messages_format
# ---------------------------------------------------------------------------

def test_get_llm_messages_format(patched_data_dir):
    """get_llm_messages returns dicts with exactly 'role' and 'content' keys."""
    session = Session.create_new("FormatTest")
    session.add_message("user", "Question?")
    session.add_message("assistant", "Answer!")

    messages = session.get_llm_messages()

    assert len(messages) == 2
    for msg in messages:
        assert set(msg.keys()) == {"role", "content"}

    assert messages[0] == {"role": "user", "content": "Question?"}
    assert messages[1] == {"role": "assistant", "content": "Answer!"}


# ---------------------------------------------------------------------------
# 4. test_get_llm_messages_truncation
# ---------------------------------------------------------------------------

def test_get_llm_messages_truncation(patched_data_dir):
    """With 30 messages and max_history=10, only the last 10 are returned."""
    session = Session.create_new("TruncTest")

    for i in range(30):
        role = "user" if i % 2 == 0 else "assistant"
        session.add_message(role, f"message {i}")

    messages = session.get_llm_messages(max_history=10)

    assert len(messages) == 10
    # The last message added was message 29 (assistant), verify it appears last
    assert messages[-1]["content"] == "message 29"
    # The first of the 10 should be message 20
    assert messages[0]["content"] == "message 20"


# ---------------------------------------------------------------------------
# 5. test_save_and_load_roundtrip
# ---------------------------------------------------------------------------

def test_save_and_load_roundtrip(patched_data_dir):
    """Full roundtrip: conversation history and knowledge tree nodes survive reload."""
    session = Session.create_new("RoundtripProject")

    # Add conversation turns
    session.add_message("user", "What is a node?")
    session.add_message("assistant", "A node is a concept in the tree.")

    # Add a knowledge tree node
    session.knowledge_tree.add_node(
        concept="AuthModule",
        description="Handles authentication logic",
        status="documented",
        tags=["auth", "security"],
    )
    session.save()

    reloaded = Session.load(session.session_id)

    # Session metadata
    assert reloaded.session_id == session.session_id
    assert reloaded.project_name == "RoundtripProject"
    assert reloaded.created_at == session.created_at

    # Conversation history
    assert len(reloaded.conversation_history) == 2
    assert reloaded.conversation_history[0]["content"] == "What is a node?"
    assert reloaded.conversation_history[1]["role"] == "assistant"

    # Knowledge tree
    matches = reloaded.knowledge_tree.find_by_concept("AuthModule")
    assert len(matches) >= 1
    node = matches[0]
    assert node.description == "Handles authentication logic"
    assert node.status == "documented"


# ---------------------------------------------------------------------------
# 6. test_load_nonexistent_raises
# ---------------------------------------------------------------------------

def test_load_nonexistent_raises(patched_data_dir):
    """Loading an unknown session_id raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        Session.load("does_not_exist")


# ---------------------------------------------------------------------------
# 7. test_list_sessions_sorted_by_last_active
# ---------------------------------------------------------------------------

def test_list_sessions_sorted_by_last_active(patched_data_dir):
    """list_sessions returns sessions with the most recently active one first."""
    older = Session.create_new("OlderProject")

    # Ensure a distinct timestamp for the second session
    time.sleep(1.1)

    newer = Session.create_new("NewerProject")

    sessions = Session.list_sessions()

    assert len(sessions) == 2
    assert sessions[0]["session_id"] == newer.session_id
    assert sessions[1]["session_id"] == older.session_id
    # Timestamps are ISO strings; lexicographic comparison is valid for UTC ISO-8601
    assert sessions[0]["last_active"] > sessions[1]["last_active"]


# ---------------------------------------------------------------------------
# 8. test_list_sessions_empty_dir
# ---------------------------------------------------------------------------

def test_list_sessions_empty_dir(tmp_path, monkeypatch):
    """list_sessions returns [] when the data dir is empty or does not exist."""
    # Case 1: directory does not exist at all
    non_existent = tmp_path / "no_such_dir"
    monkeypatch.setattr("src.session.DATA_DIR", non_existent)
    assert Session.list_sessions() == []

    # Case 2: directory exists but has no session files
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr("src.session.DATA_DIR", empty_dir)
    assert Session.list_sessions() == []


# ---------------------------------------------------------------------------
# 9. test_load_latest
# ---------------------------------------------------------------------------

def test_load_latest(patched_data_dir):
    """load_latest returns the session with the most recent last_active timestamp."""
    first = Session.create_new("FirstProject")
    time.sleep(1.1)
    second = Session.create_new("SecondProject")

    latest = Session.load_latest()

    assert latest is not None
    assert latest.session_id == second.session_id
    assert latest.project_name == "SecondProject"


# ---------------------------------------------------------------------------
# 10. test_load_latest_no_sessions
# ---------------------------------------------------------------------------

def test_load_latest_no_sessions(tmp_path, monkeypatch):
    """load_latest returns None when no sessions exist in the data directory."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr("src.session.DATA_DIR", empty_dir)

    result = Session.load_latest()
    assert result is None
