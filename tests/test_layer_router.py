"""LayerRouter dispatches a memory_type → the correct layer instance."""

import pytest

from brainai_core.domain.types import MemoryType
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.layer_router import LayerRouter


class _Stub:
    pass


def _make_router():
    l3 = _Stub(); l4 = _Stub(); l5 = _Stub(); l6 = _Stub()
    return LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6), (l3, l4, l5, l6)


def test_episodic_routes_to_l3():
    r, (l3, l4, l5, l6) = _make_router()
    assert r.route(MemoryType.EPISODIC) is l3


def test_semantic_routes_to_l4():
    r, (l3, l4, l5, l6) = _make_router()
    assert r.route(MemoryType.SEMANTIC) is l4


@pytest.mark.parametrize("mt", [MemoryType.PROCEDURAL, MemoryType.STRATEGY,
                                 MemoryType.GUARDRAIL])
def test_l5_types_route_to_l5(mt):
    r, (l3, l4, l5, l6) = _make_router()
    assert r.route(mt) is l5


def test_prospective_routes_to_l6():
    r, (l3, l4, l5, l6) = _make_router()
    assert r.route(MemoryType.PROSPECTIVE) is l6


def test_route_by_string_value():
    """Router accepts the string form (matching API memory_type field)."""
    r, (l3, l4, l5, l6) = _make_router()
    assert r.route("semantic") is l4
    assert r.route("guardrail") is l5
