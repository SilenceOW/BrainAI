"""Smoke tests for brainai-mcp. Run: uv run python tests/smoke.py"""

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


REPO_ROOT = Path(__file__).resolve().parent.parent


def _server_params() -> StdioServerParameters:
    env = {**os.environ}
    # Ensure the src/ layout is on PYTHONPATH for the subprocess.
    # uv creates editable .pth files that macOS marks UF_HIDDEN, causing
    # Python's site module to skip them. Explicit PYTHONPATH works around this.
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}:{existing}" if existing else src_path
    return StdioServerParameters(
        command="uv",
        args=[
            "run",
            "--directory",
            str(REPO_ROOT),
            "python",
            "-m",
            "brainai_mcp",
        ],
        env=env,
    )


async def _call(session: ClientSession, tool: str, **args) -> str:
    result = await session.call_tool(tool, arguments=args)
    return result.content[0].text


def _assert(condition: bool, msg: str) -> None:
    if not condition:
        print(f"❌ FAIL: {msg}")
        sys.exit(1)
    print(f"✓ {msg}")


async def test_t6_health_check(session: ClientSession) -> None:
    print("\n--- T6: health_check ---")
    result = await _call(session, "health_check")
    print(result)
    _assert("Overall: HEALTHY" in result, "T6: health_check returns HEALTHY")


async def test_t1_remember(session: ClientSession) -> None:
    print("\n--- T1: remember ---")
    result = await _call(
        session,
        "remember",
        content="works at Alles",
        type="identity",
        confidence=0.95,
    )
    print(result)
    _assert(result.startswith("Stored fact "), "T1: remember returns Stored fact")
    _assert("type=identity" in result, "T1: result mentions type")
    _assert("confidence=0.95" in result, "T1: result mentions confidence")


async def test_t2_recall_after_remember(session: ClientSession) -> None:
    print("\n--- T2: recall after remember ---")
    result = await _call(session, "recall", query="where do I work")
    print(result)
    _assert("Alles" in result, "T2: recall finds 'Alles' fact")


async def test_t3_recall_type_filter(session: ClientSession) -> None:
    print("\n--- T3: recall with type filter ---")
    # Seed a preference-type fact first
    await _call(
        session,
        "remember",
        content="prefers TypeScript over JavaScript",
        type="preference",
        confidence=0.9,
    )
    # Recall with type=identity should surface Alles, NOT TypeScript
    result = await _call(
        session,
        "recall",
        query="tell me about the user",
        type="identity",
    )
    print(result)
    _assert(
        "TypeScript" not in result,
        "T3: type=identity filter excludes preference facts",
    )


async def test_t4_recall_threshold(session: ClientSession) -> None:
    print("\n--- T4: recall threshold cuts unrelated ---")
    result = await _call(
        session,
        "recall",
        query="recipe for pizza dough with yeast and flour",
    )
    print(result)
    _assert(
        "No relevant memories found" in result,
        "T4: completely unrelated query returns empty-result message",
    )


async def test_t5_list_memories(session: ClientSession) -> None:
    print("\n--- T5: list_memories returns all facts ---")
    result = await _call(session, "list_memories", limit=50)
    print(result)
    # Prior tests (T1 + T3) have seeded at least Alles (identity) and TypeScript (preference)
    _assert("Alles" in result, "T5: list_memories contains Alles (from T1)")
    _assert(
        "TypeScript" in result,
        "T5: list_memories contains TypeScript (from T3)",
    )
    _assert("newest first" in result, "T5: list header present")


async def main() -> None:
    print(f"Launching server from: {REPO_ROOT}")
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print(f"Registered tools: {[t.name for t in tools.tools]}")
            expected = {"health_check", "remember", "recall", "list_memories"}
            actual = {t.name for t in tools.tools}
            _assert(
                expected.issubset(actual),
                f"server registers {expected} tools (got {actual})",
            )

            await test_t1_remember(session)
            await test_t2_recall_after_remember(session)
            await test_t3_recall_type_filter(session)
            await test_t4_recall_threshold(session)
            await test_t5_list_memories(session)
            await test_t6_health_check(session)

    print("\n✓✓✓ All smoke tests passed ✓✓✓")


if __name__ == "__main__":
    asyncio.run(main())
