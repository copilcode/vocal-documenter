"""Session management for persistent conversation state."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .knowledge_tree import KnowledgeTree

DATA_DIR = Path(__file__).parent.parent / "data"


class Session:
    def __init__(
        self,
        session_id: str,
        project_name: str,
        conversation_history: list,
        knowledge_tree: KnowledgeTree,
        created_at: str,
        last_active: str,
    ):
        self.session_id = session_id
        self.project_name = project_name
        self.conversation_history = conversation_history
        self.knowledge_tree = knowledge_tree
        self.created_at = created_at
        self.last_active = last_active

    @classmethod
    def create_new(cls, project_name: str) -> "Session":
        now = datetime.now(timezone.utc)
        session_id = "session_" + now.strftime("%Y%m%d_%H%M%S")
        iso = now.isoformat()
        session = cls(
            session_id=session_id,
            project_name=project_name,
            conversation_history=[],
            knowledge_tree=KnowledgeTree(project_name),
            created_at=iso,
            last_active=iso,
        )
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        session.save()
        return session

    def add_message(self, role: str, content: str) -> None:
        """Append to history and persist immediately."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self.last_active = datetime.now(timezone.utc).isoformat()
        self.save()

    def get_llm_messages(self, max_history: int = 20) -> list[dict]:
        """Return last max_history messages in OpenAI format (role + content only)."""
        recent = self.conversation_history[-max_history:]
        return [{"role": m["role"], "content": m["content"]} for m in recent]

    def save(self) -> None:
        """Atomic write to DATA_DIR / {session_id}.json"""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / f"{self.session_id}.json"
        tmp_path = path.with_suffix(".tmp")
        data = {
            "session_id": self.session_id,
            "project_name": self.project_name,
            "created_at": self.created_at,
            "last_active": self.last_active,
            "conversation_history": self.conversation_history,
            "knowledge_tree": self.knowledge_tree.to_dict(),
        }
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, session_id: str) -> "Session":
        path = DATA_DIR / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Session '{session_id}' not found at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))

        # Reconstruct tree from embedded dict
        tree_data = data["knowledge_tree"]
        # Use KnowledgeTree.load but from a dict — we need a helper approach:
        # Write tree dict to a temp in-memory path or use from_dict
        # Since KnowledgeTree.load takes a Path, serialize to temp and load
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(tree_data, f)
            tmp_tree_path = f.name
        try:
            tree = KnowledgeTree.load(Path(tmp_tree_path))
        finally:
            os.unlink(tmp_tree_path)

        return cls(
            session_id=data["session_id"],
            project_name=data["project_name"],
            conversation_history=data.get("conversation_history", []),
            knowledge_tree=tree,
            created_at=data["created_at"],
            last_active=data["last_active"],
        )

    @classmethod
    def list_sessions(cls) -> list[dict]:
        """Return session metadata sorted by last_active descending."""
        if not DATA_DIR.exists():
            return []
        sessions = []
        for path in DATA_DIR.glob("session_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                tree_data = data.get("knowledge_tree", {})
                node_count = len(tree_data.get("nodes", {}))
                sessions.append({
                    "session_id": data["session_id"],
                    "project_name": data["project_name"],
                    "last_active": data["last_active"],
                    "created_at": data["created_at"],
                    "node_count": node_count,
                })
            except Exception:
                continue
        sessions.sort(key=lambda s: s["last_active"], reverse=True)
        return sessions

    @classmethod
    def load_latest(cls) -> Optional["Session"]:
        sessions = cls.list_sessions()
        if not sessions:
            return None
        return cls.load(sessions[0]["session_id"])
