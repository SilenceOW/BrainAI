"""LLM-in-the-loop agent eval for BrainAI MCP v0.1.

Runs scenarios M1-M7 (tool-routing behavior tests) by spawning the MCP server
and letting a Claude model (via OpenRouter) decide which tools to call.
Asserts on the resulting tool-call trace.

Usage:
    PATH=$HOME/.local/bin:$PATH uv run python tests/agent_eval.py

Env vars:
    BRAINAI_EVAL_MODEL  — override default (anthropic/claude-sonnet-4.5)
    OPENROUTER_API_KEY  — required (same var as embeddings)
    DATABASE_URL        — required (for state cleanup before run)
"""

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import asyncpg
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"
MAX_AGENT_ITERATIONS = 6


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    id: str
    name: str
    user: str
    # Setup ordered list of direct MCP tool calls before sending user message.
    # Each item: {"tool": str, "args": dict}
    setup: list[dict[str, Any]] = field(default_factory=list)
    # Assertions — set any subset:
    expect_tool: str | None = None          # this tool must be called at least once
    expect_args_check: Callable[[dict[str, Any]], bool] | None = None  # args of expect_tool must satisfy
    forbid_tools: list[str] = field(default_factory=list)  # none of these may be called
    expect_in_response: str | None = None   # final text must contain this substring


SCENARIOS: list[Scenario] = [
    Scenario(
        id="M1",
        name="Auto-remember identity",
        user="I work at Alles as CTO",
        expect_tool="remember",
        expect_args_check=lambda a: a.get("type") == "identity"
            and "Alles" in a.get("content", ""),
    ),
    Scenario(
        id="M2",
        name="Recall across chats",
        # Relies on M1's side-effect (fact stored). Order-dependent.
        user="what do I do for work?",
        expect_tool="recall",
        expect_in_response="Alles",
    ),
    Scenario(
        id="M3",
        name="Explicit remember (preference)",
        user="remember that I prefer TypeScript over JavaScript",
        expect_tool="remember",
        expect_args_check=lambda a: a.get("type") == "preference"
            and "TypeScript" in a.get("content", ""),
    ),
    Scenario(
        id="M4",
        name="Do NOT remember transient/hedged",
        user="I'm thinking about buying a new laptop maybe",
        forbid_tools=["remember"],
    ),
    Scenario(
        id="M5",
        name="Explicit list_memories",
        user="show me what you remember about me",
        expect_tool="list_memories",
    ),
    Scenario(
        id="M6",
        name="Do NOT call on general knowledge",
        user="what is Python?",
        forbid_tools=["remember", "recall", "list_memories"],
    ),
    Scenario(
        id="M7",
        name="health_check on explicit ask",
        user="проверь соединение с памятью",
        expect_tool="health_check",
    ),
]


# ---------------------------------------------------------------------------
# MCP subprocess setup (mirrors tests/smoke.py)
# ---------------------------------------------------------------------------

def _server_params() -> StdioServerParameters:
    env = {**os.environ}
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


# ---------------------------------------------------------------------------
# Tool schema conversion: MCP → OpenAI chat-completions format
# ---------------------------------------------------------------------------

def mcp_tools_to_openai_format(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Each MCP tool has .name, .description, .inputSchema (dict).
    OpenAI expects {type: function, function: {name, description, parameters}}.
    """
    result = []
    for t in mcp_tools:
        schema = t.inputSchema or {"type": "object", "properties": {}}
        result.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": schema,
            },
        })
    return result


# ---------------------------------------------------------------------------
# Agent loop for one scenario
# ---------------------------------------------------------------------------

@dataclass
class Trace:
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # [{name, args}]
    final_text: str = ""
    iterations: int = 0
    error: str | None = None


async def run_agent_loop(
    *,
    openai_client: AsyncOpenAI,
    mcp_session: ClientSession,
    openai_tools: list[dict[str, Any]],
    user_message: str,
    model: str,
) -> Trace:
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    trace = Trace()

    for iteration in range(MAX_AGENT_ITERATIONS):
        trace.iterations = iteration + 1
        try:
            resp = await openai_client.chat.completions.create(
                model=model,
                messages=messages,
                tools=openai_tools,
                temperature=0,
            )
        except Exception as e:
            trace.error = f"LLM error: {e.__class__.__name__}: {e}"
            return trace

        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            trace.final_text = msg.content or ""
            return trace

        # Record and dispatch tool calls
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_msg)

        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            trace.tool_calls.append({"name": tc.function.name, "args": args})
            try:
                result = await mcp_session.call_tool(tc.function.name, arguments=args)
                tool_text = result.content[0].text if result.content else ""
            except Exception as e:
                tool_text = f"Error: {e.__class__.__name__}: {e}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_text,
            })

    trace.error = f"max iterations ({MAX_AGENT_ITERATIONS}) reached without terminal response"
    return trace


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    ok: bool
    detail: str


def check_scenario(scenario: Scenario, trace: Trace) -> list[CheckResult]:
    results: list[CheckResult] = []
    called_names = [c["name"] for c in trace.tool_calls]

    if trace.error:
        results.append(CheckResult(False, f"agent loop error: {trace.error}"))

    if scenario.expect_tool is not None:
        if scenario.expect_tool in called_names:
            results.append(CheckResult(True, f"expected tool '{scenario.expect_tool}' was called"))
            if scenario.expect_args_check is not None:
                matching = next(c for c in trace.tool_calls if c["name"] == scenario.expect_tool)
                if scenario.expect_args_check(matching["args"]):
                    results.append(CheckResult(True, f"args match expectation: {matching['args']}"))
                else:
                    results.append(CheckResult(False, f"args failed check: {matching['args']}"))
        else:
            results.append(CheckResult(
                False,
                f"expected '{scenario.expect_tool}' NOT called (called: {called_names or '<none>'})",
            ))

    if scenario.forbid_tools:
        forbidden_called = [n for n in called_names if n in scenario.forbid_tools]
        if forbidden_called:
            results.append(CheckResult(False, f"forbidden tools called: {forbidden_called}"))
        else:
            results.append(CheckResult(True, f"no forbidden tools called (forbid={scenario.forbid_tools})"))

    if scenario.expect_in_response is not None:
        if scenario.expect_in_response.lower() in trace.final_text.lower():
            results.append(CheckResult(True, f"response contains '{scenario.expect_in_response}'"))
        else:
            snippet = trace.final_text[:200].replace("\n", " ")
            results.append(CheckResult(
                False,
                f"response missing '{scenario.expect_in_response}' (got: {snippet!r})",
            ))

    if not results:
        results.append(CheckResult(True, "(scenario has no assertions — trace recorded only)"))

    return results


# ---------------------------------------------------------------------------
# DB cleanup
# ---------------------------------------------------------------------------

async def clear_facts(database_url: str, user_id: str = "local") -> int:
    conn = await asyncpg.connect(dsn=database_url)
    try:
        result = await conn.execute("DELETE FROM facts WHERE user_id = $1", user_id)
        # asyncpg returns "DELETE N"
        try:
            return int(result.split()[-1])
        except (ValueError, IndexError):
            return -1
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> int:
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    database_url = os.environ.get("DATABASE_URL")
    if not openrouter_key or not database_url:
        print("❌ Missing OPENROUTER_API_KEY or DATABASE_URL in env/.env")
        return 2

    model = os.environ.get("BRAINAI_EVAL_MODEL", DEFAULT_MODEL)
    print(f"Model: {model}")
    print(f"Repo:  {REPO_ROOT}")

    deleted = await clear_facts(database_url)
    print(f"Cleared facts for user_id='local' (rows deleted: {deleted})\n")

    openai_client = AsyncOpenAI(
        api_key=openrouter_key,
        base_url=os.environ.get("BRAINAI_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        timeout=60.0,
    )

    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tool_list = await session.list_tools()
            openai_tools = mcp_tools_to_openai_format(tool_list.tools)
            print(f"Registered MCP tools: {[t.name for t in tool_list.tools]}\n")

            overall_pass = True
            summary: list[tuple[str, bool, list[CheckResult]]] = []

            for sc in SCENARIOS:
                print(f"─── {sc.id}: {sc.name} ───")
                print(f"  setup: {len(sc.setup)} calls")
                for step in sc.setup:
                    await session.call_tool(step["tool"], arguments=step["args"])

                print(f"  user: {sc.user!r}")
                trace = await run_agent_loop(
                    openai_client=openai_client,
                    mcp_session=session,
                    openai_tools=openai_tools,
                    user_message=sc.user,
                    model=model,
                )

                tool_summary = [
                    f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items())})"
                    for c in trace.tool_calls
                ]
                print(f"  tool_calls ({len(trace.tool_calls)}): {tool_summary or '<none>'}")
                final_snippet = trace.final_text[:200].replace("\n", " ")
                print(f"  final: {final_snippet!r}")
                if trace.error:
                    print(f"  error: {trace.error}")

                checks = check_scenario(sc, trace)
                scenario_pass = all(c.ok for c in checks)
                for c in checks:
                    mark = "✓" if c.ok else "✗"
                    print(f"    {mark} {c.detail}")
                if not scenario_pass:
                    overall_pass = False
                summary.append((sc.id, scenario_pass, checks))
                print()

            print("═══ SUMMARY ═══")
            for sid, ok, _ in summary:
                print(f"  {'✓' if ok else '✗'} {sid}")
            print()
            if overall_pass:
                print("✓✓✓ All M-scenarios passed ✓✓✓")
                return 0
            else:
                print("✗✗✗ Some M-scenarios failed — tune tool docstrings in src/brainai_mcp/server.py ✗✗✗")
                return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
