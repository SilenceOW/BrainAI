"""Smoke tests for seed_demo_data.py — verifies data shape without DB."""

import os
import sys
from uuid import UUID

import pytest

# Import the constants directly — no DB needed for these tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.seed_demo_data import (
    ALL_MEMORIES,
    COMPANION_EDGES,
    COMPANION_MEMORIES,
    CORPORATE_EDGES,
    CORPORATE_MEMORIES,
    EDTECH_EDGES,
    EDTECH_MEMORIES,
    ZERO_EMBEDDING,
    ts,
)


def test_zero_embedding_length():
    assert len(ZERO_EMBEDDING) == 1536


def test_ts_parses_iso():
    dt = ts("2025-09-15T18:30:00Z")
    assert dt.year == 2025
    assert dt.month == 9
    assert dt.tzinfo is not None


class TestEdtechArchetype:
    def test_memory_count(self):
        # At least 15 memories across all layers
        assert len(EDTECH_MEMORIES) >= 15

    def test_all_ids_are_valid_uuids(self):
        for m in EDTECH_MEMORIES:
            UUID(m["id"])  # raises if invalid

    def test_all_user_ids_correct(self):
        for m in EDTECH_MEMORIES:
            assert m["user_id"] == "masha-volkova"

    def test_retracted_ogegoal_has_invalid_at(self):
        retracted = [m for m in EDTECH_MEMORIES if "ОГЭ" in m["content"] and m.get("invalid_at")]
        assert len(retracted) >= 1, "Should have at least one retracted ОГЭ memory"

    def test_active_ege_goal_no_invalid_at(self):
        active = [m for m in EDTECH_MEMORIES if "ЕГЭ" in m["content"] and not m.get("invalid_at")]
        assert len(active) >= 1, "Should have at least one active ЕГЭ memory"

    def test_evolved_from_edge_exists(self):
        edge_types = {e["edge_type"] for e in EDTECH_EDGES}
        assert "evolved_from" in edge_types

    def test_valid_at_required_on_all_memories(self):
        for m in EDTECH_MEMORIES:
            assert "valid_at" in m, f"Memory {m['id']} missing valid_at"

    def test_at_least_five_invalidated(self):
        retracted = [m for m in EDTECH_MEMORIES if m.get("invalid_at")]
        assert len(retracted) >= 5, f"Need ≥5 retracted, got {len(retracted)}"


class TestCorporateArchetype:
    def test_memory_count(self):
        assert len(CORPORATE_MEMORIES) >= 15

    def test_all_user_ids_correct(self):
        for m in CORPORATE_MEMORIES:
            assert m["user_id"] == "james-whitfield"

    def test_three_title_evolution_nodes(self):
        # Senior Associate → EM (acting) → Engagement Manager
        title_mems = [
            m for m in CORPORATE_MEMORIES
            if m.get("canonical_entity") == "James Whitfield"
        ]
        assert len(title_mems) == 3

    def test_career_chain_has_two_retractions(self):
        retracted = [m for m in CORPORATE_MEMORIES if m.get("invalid_at") and m.get("canonical_entity") == "James Whitfield"]
        assert len(retracted) == 2

    def test_evolved_from_edges_count(self):
        ef_edges = [e for e in CORPORATE_EDGES if e["edge_type"] == "evolved_from"]
        assert len(ef_edges) >= 2

    def test_at_least_four_invalidated(self):
        retracted = [m for m in CORPORATE_MEMORIES if m.get("invalid_at")]
        assert len(retracted) >= 4, f"Need ≥4 retracted, got {len(retracted)}"


class TestCompanionArchetype:
    def test_memory_count(self):
        assert len(COMPANION_MEMORIES) >= 15

    def test_all_user_ids_correct(self):
        for m in COMPANION_MEMORIES:
            assert m["user_id"] == "ellie-martinez"

    def test_luna_kidney_retraction_exists(self):
        kidney = [
            m for m in COMPANION_MEMORIES
            if "kidney" in m["content"].lower() and m.get("invalid_at")
        ]
        assert len(kidney) == 1

    def test_luna_healthy_active_exists(self):
        healthy = [
            m for m in COMPANION_MEMORIES
            if "Luna" in m["content"] and "healthy" in m["content"] and not m.get("invalid_at")
        ]
        assert len(healthy) >= 1

    def test_alex_grief_retraction_exists(self):
        retracted = [
            m for m in COMPANION_MEMORIES
            if "Alex" in m["content"] and m.get("invalid_at")
        ]
        assert len(retracted) >= 1

    def test_evolved_from_luna_chain(self):
        ef_edges = [e for e in COMPANION_EDGES if e["edge_type"] == "evolved_from"]
        assert len(ef_edges) >= 2

    def test_at_least_five_invalidated(self):
        retracted = [m for m in COMPANION_MEMORIES if m.get("invalid_at")]
        assert len(retracted) >= 5, f"Need ≥5 retracted, got {len(retracted)}"


class TestAllMemoriesRegistry:
    def test_three_archetypes_registered(self):
        assert len(ALL_MEMORIES) == 3

    def test_user_ids_match(self):
        user_ids = [a[0] for a in ALL_MEMORIES]
        assert "masha-volkova" in user_ids
        assert "james-whitfield" in user_ids
        assert "ellie-martinez" in user_ids
