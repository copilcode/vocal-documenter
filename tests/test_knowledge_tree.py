"""Comprehensive unit tests for KnowledgeTree and KnowledgeNode."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.knowledge_tree import KnowledgeNode, KnowledgeTree, STATUS_ORDER


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tree():
    """A fresh KnowledgeTree for each test."""
    return KnowledgeTree(project_name="Test Project")


@pytest.fixture
def populated_tree():
    """Tree with a small hierarchy: root -> alpha -> beta (grandchild)."""
    t = KnowledgeTree(project_name="Populated Project")
    t.add_node("Alpha", description="First child", status="partial")
    t.add_node("Beta", description="Grandchild of root", parent_concept="Alpha", status="undocumented")
    t.add_node("Gamma", description="Second child of root", status="documented")
    return t


# ---------------------------------------------------------------------------
# 1. test_init_creates_root
# ---------------------------------------------------------------------------


def test_init_creates_root(tree):
    """Tree initialises with exactly one node whose concept matches the project name."""
    assert tree.root_id is not None
    root = tree.nodes[tree.root_id]
    assert root.concept == "Test Project"
    assert root.parent_id is None
    assert root.node_id == tree.root_id


# ---------------------------------------------------------------------------
# 2. test_add_node_to_root
# ---------------------------------------------------------------------------


def test_add_node_to_root(tree):
    """Adding a node without parent_concept attaches it directly to root."""
    node = tree.add_node("Feature A", description="Some feature")
    root = tree.nodes[tree.root_id]

    assert node.node_id in tree.nodes
    assert node.parent_id == tree.root_id
    assert node.node_id in root.children_ids


# ---------------------------------------------------------------------------
# 3. test_add_node_with_parent
# ---------------------------------------------------------------------------


def test_add_node_with_parent(tree):
    """Adding a node with parent_concept finds that parent and attaches the new node."""
    parent = tree.add_node("Module X")
    child = tree.add_node("Sub-feature", parent_concept="Module X")

    assert child.parent_id == parent.node_id
    assert child.node_id in parent.children_ids


# ---------------------------------------------------------------------------
# 4. test_add_node_invalid_parent
# ---------------------------------------------------------------------------


def test_add_node_invalid_parent(tree):
    """Adding a node with an unknown parent_concept raises ValueError."""
    with pytest.raises(ValueError, match="not found in tree"):
        tree.add_node("Orphan", parent_concept="NonExistentConcept")


# ---------------------------------------------------------------------------
# 5. test_update_node_by_concept
# ---------------------------------------------------------------------------


def test_update_node_by_concept(tree):
    """update_node changes description and status on the matched node."""
    tree.add_node("API Layer", description="Old description", status="undocumented")
    updated = tree.update_node("API Layer", description="New description", status="partial")

    assert updated.description == "New description"
    assert updated.status == "partial"


# ---------------------------------------------------------------------------
# 6. test_update_node_invalid_status
# ---------------------------------------------------------------------------


def test_update_node_invalid_status(tree):
    """update_node raises ValueError when given a status not in STATUS_ORDER."""
    tree.add_node("Database", status="undocumented")
    with pytest.raises(ValueError, match="Invalid status"):
        tree.update_node("Database", status="unknown_status")


# ---------------------------------------------------------------------------
# 7. test_update_node_not_found
# ---------------------------------------------------------------------------


def test_update_node_not_found(tree):
    """update_node raises ValueError when the concept cannot be found."""
    with pytest.raises(ValueError, match="not found"):
        tree.update_node("GhostConcept", description="Irrelevant")


# ---------------------------------------------------------------------------
# 8. test_find_by_concept_partial_match
# ---------------------------------------------------------------------------


def test_find_by_concept_partial_match(tree):
    """find_by_concept returns nodes whose concept contains the search string."""
    tree.add_node("Authentication Service")
    tree.add_node("Authorization Service")
    tree.add_node("Logging")

    results = tree.find_by_concept("service")
    concepts = [n.concept for n in results]
    assert "Authentication Service" in concepts
    assert "Authorization Service" in concepts
    assert "Logging" not in concepts


# ---------------------------------------------------------------------------
# 9. test_get_underdocumented_shallower_first
# ---------------------------------------------------------------------------


def test_get_underdocumented_shallower_first(populated_tree):
    """get_underdocumented sorts by (status_priority, depth): undocumented before
    partial, and within the same status shallower nodes come first."""
    results = populated_tree.get_underdocumented(max_count=10)
    # Only undocumented/partial nodes; Gamma (documented) must be absent
    concepts = [n.concept for n in results]
    assert "Gamma" not in concepts

    # Build the expected sort keys and verify results are ordered by them
    sort_keys = [
        (STATUS_ORDER.index(n.status), populated_tree._depth(n.node_id))
        for n in results
    ]
    assert sort_keys == sorted(sort_keys), (
        f"Results are not sorted by (status_priority, depth): {sort_keys}"
    )

    # Specifically confirm that within the 'undocumented' bucket, root (depth 0)
    # precedes Beta (depth 2), and that Alpha (partial, depth 1) comes after all
    # undocumented nodes.
    statuses = [n.status for n in results]
    undocumented_indices = [i for i, s in enumerate(statuses) if s == "undocumented"]
    partial_indices = [i for i, s in enumerate(statuses) if s == "partial"]
    if undocumented_indices and partial_indices:
        assert max(undocumented_indices) < min(partial_indices), (
            "All undocumented nodes must appear before any partial node"
        )


# ---------------------------------------------------------------------------
# 10. test_get_underdocumented_excludes_documented
# ---------------------------------------------------------------------------


def test_get_underdocumented_excludes_documented(tree):
    """get_underdocumented never returns nodes with status 'documented' or 'validated'."""
    tree.add_node("Fully Documented", status="documented")
    tree.add_node("Validated Node", status="validated")
    tree.add_node("Partial Node", status="partial")

    results = tree.get_underdocumented(max_count=10)
    statuses = {n.status for n in results}
    assert "documented" not in statuses
    assert "validated" not in statuses


# ---------------------------------------------------------------------------
# 11. test_flag_inconsistency
# ---------------------------------------------------------------------------


def test_flag_inconsistency(tree):
    """flag_inconsistency records the inconsistency and sets the flag on the node."""
    tree.add_node("Payment Module", status="partial")
    tree.flag_inconsistency("Payment Module", "Description contradicts implementation notes")

    node = tree._find_node_by_concept("Payment Module")
    assert node.inconsistency_flag is True
    assert node.inconsistency_note == "Description contradicts implementation notes"

    assert len(tree.inconsistencies) == 1
    entry = tree.inconsistencies[0]
    assert entry["concept"] == "Payment Module"
    assert entry["resolved"] is False
    assert "Description contradicts" in entry["note"]


# ---------------------------------------------------------------------------
# 12. test_get_summary
# ---------------------------------------------------------------------------


def test_get_summary(tree):
    """get_summary returns correct total, status counts, and completion_pct."""
    tree.add_node("N1", status="undocumented")
    tree.add_node("N2", status="partial")
    tree.add_node("N3", status="documented")
    tree.add_node("N4", status="validated")

    summary = tree.get_summary()

    # 4 explicit nodes + 1 root = 5 total
    assert summary["total_nodes"] == 5
    assert summary["by_status"]["undocumented"] == 2  # root + N1
    assert summary["by_status"]["partial"] == 1
    assert summary["by_status"]["documented"] == 1
    assert summary["by_status"]["validated"] == 1

    # documented + validated = 2 out of 5 => 40.0 %
    assert summary["completion_pct"] == 40.0
    assert summary["project_name"] == "Test Project"


# ---------------------------------------------------------------------------
# 13. test_save_and_load
# ---------------------------------------------------------------------------


def test_save_and_load(tree, tmp_path):
    """Saving and loading a tree produces an identical data structure."""
    tree.add_node("Persistence Layer", description="Handles DB", status="partial", tags=["db", "io"])
    child = tree.add_node("ORM", parent_concept="Persistence Layer", status="documented")
    tree.flag_inconsistency("Persistence Layer", "Contradicts schema docs")

    save_path = tmp_path / "tree.json"
    tree.save(save_path)

    loaded = KnowledgeTree.load(save_path)

    assert loaded.project_name == tree.project_name
    assert loaded.root_id == tree.root_id
    assert set(loaded.nodes.keys()) == set(tree.nodes.keys())

    for nid, original_node in tree.nodes.items():
        loaded_node = loaded.nodes[nid]
        assert loaded_node.concept == original_node.concept
        assert loaded_node.description == original_node.description
        assert loaded_node.status == original_node.status
        assert loaded_node.tags == original_node.tags
        assert loaded_node.parent_id == original_node.parent_id
        assert loaded_node.children_ids == original_node.children_ids
        assert loaded_node.inconsistency_flag == original_node.inconsistency_flag
        assert loaded_node.inconsistency_note == original_node.inconsistency_note

    assert len(loaded.inconsistencies) == len(tree.inconsistencies)
    assert loaded.inconsistencies[0]["note"] == tree.inconsistencies[0]["note"]

    # Verify ORM node is accessible through the loaded tree
    loaded_orm = loaded._find_node_by_concept("ORM")
    assert loaded_orm is not None
    assert loaded_orm.node_id == child.node_id


# ---------------------------------------------------------------------------
# 14. test_save_is_atomic
# ---------------------------------------------------------------------------


def test_save_is_atomic(tree, tmp_path):
    """save() writes to a .tmp file and renames it atomically via os.replace."""
    save_path = tmp_path / "tree.json"
    expected_tmp = save_path.with_suffix(".tmp")

    replaced_src = []

    original_replace = os.replace

    def spy_replace(src, dst):
        replaced_src.append(Path(src))
        original_replace(src, dst)

    with patch("src.knowledge_tree.os.replace", side_effect=spy_replace):
        tree.save(save_path)

    assert len(replaced_src) == 1, "os.replace should be called exactly once"
    assert replaced_src[0] == expected_tmp, (
        f"Expected os.replace to be called with the .tmp path {expected_tmp}, "
        f"got {replaced_src[0]}"
    )
    # Final file must exist and be valid JSON
    assert save_path.exists()
    data = json.loads(save_path.read_text(encoding="utf-8"))
    assert data["project_name"] == tree.project_name


# ---------------------------------------------------------------------------
# 15. test_to_text_summary_contains_concepts
# ---------------------------------------------------------------------------


def test_to_text_summary_contains_concepts(populated_tree):
    """to_text_summary includes the concept name of every node in the tree."""
    summary_text = populated_tree.to_text_summary()

    for node in populated_tree.nodes.values():
        assert node.concept in summary_text, (
            f"Concept '{node.concept}' not found in text summary"
        )

    # Verify project name header is present
    assert populated_tree.project_name in summary_text
    # Verify completion line is present
    assert "Complétion" in summary_text


# ---------------------------------------------------------------------------
# 16. test_depth_calculation
# ---------------------------------------------------------------------------


def test_depth_calculation(tree):
    """Root has depth 0, its child depth 1, and a grandchild depth 2."""
    root_depth = tree._depth(tree.root_id)
    assert root_depth == 0, f"Root depth should be 0, got {root_depth}"

    child = tree.add_node("Child Node")
    child_depth = tree._depth(child.node_id)
    assert child_depth == 1, f"Child depth should be 1, got {child_depth}"

    grandchild = tree.add_node("Grandchild Node", parent_concept="Child Node")
    grandchild_depth = tree._depth(grandchild.node_id)
    assert grandchild_depth == 2, f"Grandchild depth should be 2, got {grandchild_depth}"
