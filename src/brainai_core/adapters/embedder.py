"""Module-level helper. Wraps OpenRouterAdapter.embed for callers that don't
want to pass the adapter instance through every layer."""

from brainai_core.adapters.openrouter import OpenRouterAdapter


async def embed(text: str, adapter: OpenRouterAdapter) -> list[float]:
    return await adapter.embed(text)
