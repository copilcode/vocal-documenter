"""Knowledge tree for project documentation."""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

STATUS_ORDER = ["undocumented", "partial", "documented", "validated"]

STATUS_ICONS = {
    "undocumented": "○",
    "partial": "◐",
    "documented": "●",
    "validated": "✓",
}


@dataclass
class KnowledgeNode:
    concept: str
    description: str = ""
    status: str = "undocumented"
    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    children_ids: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    inconsistency_flag: bool = False
    inconsistency_note: str = ""

    def update(self, description: str = None, status: str = None, tags: list = None):
        if description is not None:
            self.description = description
        if status is not None:
            if status not in STATUS_ORDER:
                raise ValueError(f"Invalid status '{status}'. Must be one of {STATUS_ORDER}")
            self.status = status
        if tags is not None:
            self.tags = tags
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeNode":
        return cls(**data)


class KnowledgeTree:
    def __init__(self, project_name: str = "Untitled Project"):
        self.project_name = project_name
        self.nodes: dict[str, KnowledgeNode] = {}
        self.root_id: Optional[str] = None
        self.inconsistencies: list[dict] = []
        self.created_at = datetime.now(timezone.utc).isoformat()
        self._init_root()

    def _init_root(self):
        root = KnowledgeNode(concept=self.project_name, description="Nœud racine du projet", status="undocumented")
        self.nodes[root.node_id] = root
        self.root_id = root.node_id

    def _find_node_by_concept(self, concept: str) -> Optional[KnowledgeNode]:
        """Find a node by exact or partial concept name (case-insensitive)."""
        concept_lower = concept.lower()
        # Try exact match first
        for n in self.nodes.values():
            if n.concept.lower() == concept_lower:
                return n
        # Try partial match
        for n in self.nodes.values():
            if concept_lower in n.concept.lower():
                return n
        return None

    def add_node(
        self,
        concept: str,
        description: str = "",
        parent_concept: str = None,
        status: str = "undocumented",
        tags: list = None,
    ) -> KnowledgeNode:
        """Add a new node. parent_concept=None attaches to root."""
        if parent_concept:
            parent = self._find_node_by_concept(parent_concept)
            if parent is None:
                raise ValueError(f"Parent concept '{parent_concept}' not found in tree")
            parent_id = parent.node_id
        else:
            parent_id = self.root_id

        if status not in STATUS_ORDER:
            status = "undocumented"

        node = KnowledgeNode(
            concept=concept,
            description=description,
            status=status,
            parent_id=parent_id,
            tags=tags or [],
        )
        self.nodes[node.node_id] = node
        self.nodes[parent_id].children_ids.append(node.node_id)
        return node

    def update_node(
        self,
        concept: str,
        description: str = None,
        status: str = None,
        tags: list = None,
    ) -> KnowledgeNode:
        """Update node by concept name."""
        node = self._find_node_by_concept(concept)
        if node is None:
            raise ValueError(f"Node with concept '{concept}' not found")
        node.update(description=description, status=status, tags=tags)
        return node

    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        return self.nodes.get(node_id)

    def find_by_concept(self, concept: str) -> list[KnowledgeNode]:
        concept_lower = concept.lower()
        return [n for n in self.nodes.values() if concept_lower in n.concept.lower()]

    def _depth(self, node_id: str) -> int:
        depth = 0
        current_id = node_id
        visited = set()
        while self.nodes[current_id].parent_id and current_id not in visited:
            visited.add(current_id)
            current_id = self.nodes[current_id].parent_id
            depth += 1
            if depth > 100:
                break
        return depth

    def get_underdocumented(self, max_count: int = 5) -> list[KnowledgeNode]:
        """Return nodes needing documentation, shallower first (root-level gaps asked first)."""
        underdoc = [n for n in self.nodes.values() if n.status in ("undocumented", "partial")]
        underdoc.sort(key=lambda n: (STATUS_ORDER.index(n.status), self._depth(n.node_id)))
        return underdoc[:max_count]

    def flag_inconsistency(self, concept: str, note: str):
        node = self._find_node_by_concept(concept)
        node_id = node.node_id if node else "unknown"
        if node:
            node.inconsistency_flag = True
            node.inconsistency_note = note
        self.inconsistencies.append({
            "concept": concept,
            "node_id": node_id,
            "note": note,
            "flagged_at": datetime.now(timezone.utc).isoformat(),
            "resolved": False,
        })

    def get_summary(self) -> dict:
        total = len(self.nodes)
        by_status = {s: sum(1 for n in self.nodes.values() if n.status == s) for s in STATUS_ORDER}
        documented_count = by_status["documented"] + by_status["validated"]
        return {
            "project_name": self.project_name,
            "total_nodes": total,
            "by_status": by_status,
            "open_inconsistencies": sum(1 for i in self.inconsistencies if not i["resolved"]),
            "completion_pct": round(documented_count / max(total, 1) * 100, 1),
        }

    def to_text_summary(self) -> str:
        """Compact multi-line summary for injection into LLM system prompt."""
        lines = [f"Projet : {self.project_name}", ""]

        def _render(node_id: str, indent: int = 0):
            n = self.nodes.get(node_id)
            if not n:
                return
            icon = STATUS_ICONS.get(n.status, "?")
            prefix = "  " * indent
            desc_preview = ""
            if n.description:
                desc_preview = f" — {n.description[:70]}{'…' if len(n.description) > 70 else ''}"
            incons = " ⚠" if n.inconsistency_flag else ""
            lines.append(f"{prefix}{icon} {n.concept} [{n.status}]{desc_preview}{incons}")
            for child_id in n.children_ids:
                _render(child_id, indent + 1)

        if self.root_id:
            _render(self.root_id)

        summary = self.get_summary()
        lines.append("")
        lines.append(f"Complétion : {summary['completion_pct']}% | Nœuds : {summary['total_nodes']}")
        if summary["open_inconsistencies"]:
            lines.append(f"⚠ {summary['open_inconsistencies']} incohérence(s) ouverte(s)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "project_name": self.project_name,
            "root_id": self.root_id,
            "created_at": self.created_at,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "inconsistencies": self.inconsistencies,
        }

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: Path) -> "KnowledgeTree":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        tree = cls.__new__(cls)
        tree.project_name = data["project_name"]
        tree.root_id = data["root_id"]
        tree.created_at = data["created_at"]
        tree.inconsistencies = data.get("inconsistencies", [])
        tree.nodes = {nid: KnowledgeNode.from_dict(ndata) for nid, ndata in data["nodes"].items()}
        return tree
