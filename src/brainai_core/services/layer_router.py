"""Routes a memory_type to its owning layer store.

Phase 2.5: used by POST /v1/memories. Phase 3 (Consolidator) will reuse
this to dispatch promoted L2 candidates into the right long-term layer."""

from brainai_core.domain.types import MemoryType
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore


# Each layer exposes the same .insert(memory, client_id=...) signature
# (after Task 3); the route() return type is intentionally `object` to keep
# the router decoupled from any one store interface.
LayerStore = (
    L3EpisodicStore | L4SemanticStore | L5SkillsStore | L6ProspectiveStore
)


class LayerRouter:
    """Pure dispatch table. No state besides the four store references."""

    def __init__(
        self,
        l3: L3EpisodicStore,
        l4: L4SemanticStore,
        l5: L5SkillsStore,
        l6: L6ProspectiveStore,
    ):
        self._table: dict[str, LayerStore] = {
            MemoryType.EPISODIC.value:    l3,
            MemoryType.SEMANTIC.value:    l4,
            MemoryType.PROCEDURAL.value:  l5,
            MemoryType.STRATEGY.value:    l5,
            MemoryType.GUARDRAIL.value:   l5,
            MemoryType.PROSPECTIVE.value: l6,
        }

    def route(self, memory_type: MemoryType | str) -> LayerStore:
        key = memory_type.value if isinstance(memory_type, MemoryType) else memory_type
        try:
            return self._table[key]
        except KeyError as e:
            raise ValueError(f"unknown memory_type: {key!r}") from e
