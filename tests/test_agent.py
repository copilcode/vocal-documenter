"""Tests for the GPT-4o documentation agent."""
from __future__ import annotations

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.agent import Agent
from src.session import Session


@pytest.fixture
def patched_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("src.session.DATA_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def session(patched_data_dir):
    return Session.create_new("Test Project")


@pytest.fixture
def agent(mock_client, session):
    return Agent(mock_client, session)


# ─── Helpers ────────────────────────────────────────────────────────────────

def make_response(content: str, tool_calls=None):
    """Build a mock OpenAI chat completion response."""
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls or []
    response = MagicMock()
    response.choices = [MagicMock(message=message)]
    return response


def make_tool_call(name: str, arguments: dict, call_id: str = "call_001"):
    """Build a mock tool_call object."""
    tc = MagicMock()
    tc.id = call_id
    tc.function.name = name
    tc.function.arguments = json.dumps(arguments)
    return tc


# ─── respond() tests ────────────────────────────────────────────────────────

def test_respond_simple_text(agent, mock_client):
    """respond() returns the LLM's text when no tool calls are made."""
    mock_client.chat.completions.create.return_value = make_response(
        "Super, parle-moi de l'architecture backend."
    )
    result = agent.respond("Je veux créer une app web.")
    assert result == "Super, parle-moi de l'architecture backend."


def test_respond_adds_user_and_assistant_to_history(agent, mock_client):
    """Both user input and assistant response are persisted in conversation history."""
    mock_client.chat.completions.create.return_value = make_response("Noté !")
    agent.respond("Mon projet s'appelle Foo.")
    roles = [m["role"] for m in agent.session.conversation_history]
    assert "user" in roles
    assert "assistant" in roles
    contents = [m["content"] for m in agent.session.conversation_history]
    assert "Mon projet s'appelle Foo." in contents
    assert "Noté !" in contents


def test_respond_with_add_node_tool_call(agent, mock_client):
    """respond() executes add_knowledge_node tool call and adds node to tree."""
    tc = make_tool_call("add_knowledge_node", {
        "concept": "Authentification",
        "description": "Module de connexion utilisateur",
        "status": "partial",
    })
    mock_client.chat.completions.create.side_effect = [
        make_response(None, tool_calls=[tc]),
        make_response("J'ai noté le module d'authentification."),
    ]
    result = agent.respond("Je veux une authentification par email.")
    assert result == "J'ai noté le module d'authentification."
    nodes = agent.session.knowledge_tree.find_by_concept("Authentification")
    assert len(nodes) == 1
    assert nodes[0].status == "partial"


def test_respond_with_update_node_tool_call(agent, mock_client):
    """respond() executes update_knowledge_node and updates existing node."""
    agent.session.knowledge_tree.add_node("Base de données", description="PostgreSQL")
    tc = make_tool_call("update_knowledge_node", {
        "concept": "Base de données",
        "status": "documented",
        "description": "PostgreSQL avec réplication",
    })
    mock_client.chat.completions.create.side_effect = [
        make_response(None, tool_calls=[tc]),
        make_response("Mis à jour."),
    ]
    agent.respond("On utilise PostgreSQL avec réplication.")
    nodes = agent.session.knowledge_tree.find_by_concept("Base de données")
    assert nodes[0].status == "documented"
    assert "réplication" in nodes[0].description


def test_respond_with_flag_inconsistency_tool_call(agent, mock_client):
    """respond() executes flag_inconsistency and records it in the tree."""
    agent.session.knowledge_tree.add_node("API", description="REST")
    tc = make_tool_call("flag_inconsistency", {
        "concept": "API",
        "note": "Tu as mentionné REST et GraphQL dans le même projet.",
    })
    mock_client.chat.completions.create.side_effect = [
        make_response(None, tool_calls=[tc]),
        make_response("J'ai signalé l'incohérence."),
    ]
    agent.respond("On utilise REST... ou peut-être GraphQL.")
    assert len(agent.session.knowledge_tree.inconsistencies) == 1


def test_respond_multiple_tool_calls_in_sequence(agent, mock_client):
    """Agent can handle multiple tool calls across two iterations."""
    tc1 = make_tool_call("add_knowledge_node", {
        "concept": "Frontend",
        "description": "React app",
        "status": "partial",
    }, call_id="call_001")
    tc2 = make_tool_call("add_knowledge_node", {
        "concept": "Backend",
        "description": "FastAPI",
        "status": "partial",
    }, call_id="call_002")
    mock_client.chat.completions.create.side_effect = [
        make_response(None, tool_calls=[tc1, tc2]),
        make_response("J'ai noté le frontend et le backend."),
    ]
    result = agent.respond("J'ai React en front et FastAPI en back.")
    assert result == "J'ai noté le frontend et le backend."
    assert len(agent.session.knowledge_tree.find_by_concept("Frontend")) == 1
    assert len(agent.session.knowledge_tree.find_by_concept("Backend")) == 1


def test_respond_returns_fallback_after_max_iterations(agent, mock_client):
    """respond() returns fallback text if tool calls never stop (max 5 iterations)."""
    tc = make_tool_call("add_knowledge_node", {
        "concept": "Loop",
        "description": "Infinite loop node",
        "status": "undocumented",
    })
    # Always return a tool call — never a final response
    mock_client.chat.completions.create.return_value = make_response(None, tool_calls=[tc])
    result = agent.respond("Test infinite loop")
    assert "notes" in result.lower() or "explorer" in result.lower()
    assert mock_client.chat.completions.create.call_count == 5


def test_respond_tool_call_with_unknown_tool(agent, mock_client):
    """Unknown tool names return an error JSON but do not crash the agent."""
    tc = make_tool_call("nonexistent_tool", {"foo": "bar"})
    mock_client.chat.completions.create.side_effect = [
        make_response(None, tool_calls=[tc]),
        make_response("Désolé, je ne connais pas cet outil."),
    ]
    result = agent.respond("Test unknown tool")
    assert result == "Désolé, je ne connais pas cet outil."


# ─── _build_system_message() tests ──────────────────────────────────────────

def test_system_message_contains_tree_summary(agent):
    """System message includes the current knowledge tree state."""
    agent.session.knowledge_tree.add_node("Paiement", description="Stripe integration")
    msg = agent._build_system_message()
    assert "Paiement" in msg


def test_system_message_contains_underdocumented_nodes(agent):
    """System message lists underdocumented concepts."""
    agent.session.knowledge_tree.add_node("Module inconnu", description="")
    msg = agent._build_system_message()
    assert "Module inconnu" in msg


# ─── generate_resume() tests ────────────────────────────────────────────────

def test_generate_resume_new_session_no_api_call(agent, mock_client):
    """For a brand-new session, resume is returned without calling the API."""
    result = agent.generate_resume()
    mock_client.chat.completions.create.assert_not_called()
    assert "Test Project" in result


def test_generate_resume_existing_session_calls_api(agent, mock_client, session):
    """For an existing session with history, generate_resume calls the API."""
    session.add_message("user", "Mon projet est une app mobile.")
    session.add_message("assistant", "Intéressant ! Quelle plateforme ?")
    mock_client.chat.completions.create.return_value = make_response(
        "On travaillait sur une app mobile iOS."
    )
    result = agent.generate_resume()
    assert result == "On travaillait sur une app mobile iOS."
    mock_client.chat.completions.create.assert_called_once()


# ─── _execute_tool() edge cases ─────────────────────────────────────────────

def test_execute_tool_add_node_returns_node_id(agent):
    result_json = agent._execute_tool("add_knowledge_node", {
        "concept": "Cache",
        "description": "Redis cache",
        "status": "undocumented",
    })
    result = json.loads(result_json)
    assert result["ok"] is True
    assert "node_id" in result
    assert result["concept"] == "Cache"


def test_execute_tool_update_nonexistent_node_returns_error(agent):
    result_json = agent._execute_tool("update_knowledge_node", {
        "concept": "Nœud inexistant",
        "status": "documented",
    })
    result = json.loads(result_json)
    assert result["ok"] is False
    assert "error" in result


def test_execute_tool_saves_session(agent):
    """Tool execution persists the session to disk."""
    agent._execute_tool("add_knowledge_node", {
        "concept": "Notification",
        "description": "Push notifications",
        "status": "undocumented",
    })
    # Reload from disk and verify the node is there
    loaded = Session.load(agent.session.session_id)
    assert len(loaded.knowledge_tree.find_by_concept("Notification")) == 1
