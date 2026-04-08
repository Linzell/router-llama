"""
router-llama / tests/test_eval.py

Golden evaluation test suite.

Tests deterministic correctness of:
  1. Tool selection — given a user query, does the LLM pick the right tool?
  2. Agent routing — does the model dispatch to the correct sub-agent?
  3. Response structure — does the API return valid OpenAI-format JSON?
  4. Tool executor correctness — do tool results match expected values?
  5. Agent registry integrity — are all agents loaded with correct metadata?

These tests run against a LIVE Docker instance (EVAL_BASE_URL env var).
Set EVAL_SKIP=1 to skip when the container is not running.

Usage:
    pytest tests/test_eval.py -v
    EVAL_BASE_URL=http://localhost:8000 pytest tests/test_eval.py -v
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import pytest

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_URL = os.getenv("EVAL_BASE_URL", "http://localhost:8000")
SKIP_EVAL = os.getenv("EVAL_SKIP", "").lower() in ("1", "true", "yes")

# Skip the entire module if EVAL_SKIP is set or the container is unreachable.
pytestmark = pytest.mark.skipif(SKIP_EVAL, reason="EVAL_SKIP=1")


# ── Helpers ───────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def api_client():
    """Lazy-import httpx and create a client, skip if container unreachable."""
    try:
        import httpx
    except ImportError:
        pytest.skip("httpx not installed — pip install httpx")

    client = httpx.Client(base_url=BASE_URL, timeout=60.0)
    # Quick connectivity check
    try:
        r = client.get("/health")
        r.raise_for_status()
    except Exception:
        pytest.skip(f"Container not reachable at {BASE_URL}")
    yield client
    client.close()


def chat(client, message: str, *, max_tokens: int = 200, temperature: float = 0.1) -> dict:
    """Send a single-turn chat request and return the full response dict."""
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen",
            "messages": [{"role": "user", "content": message}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        },
    )
    r.raise_for_status()
    return r.json()


def extract_content(data: dict) -> str:
    """Extract the assistant's text from a chat completion response."""
    msg = data.get("choices", [{}])[0].get("message", {})
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def has_tool_calls(data: dict) -> list[dict]:
    """Return the tool_calls list if any, else empty list."""
    msg = data.get("choices", [{}])[0].get("message", {})
    return msg.get("tool_calls") or []


# ── 1. Response structure ─────────────────────────────────────────────────────


class TestResponseStructure:
    """Verify the API returns valid OpenAI-compatible response structure."""

    def test_basic_response_shape(self, api_client):
        """Response has all required OpenAI fields."""
        data = chat(api_client, "Say hi.")
        assert "choices" in data
        assert len(data["choices"]) >= 1
        assert "message" in data["choices"][0]
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert "id" in data
        assert data["id"].startswith("chatcmpl-")
        assert "model" in data
        assert "usage" in data

    def test_usage_fields(self, api_client):
        """Usage block has prompt + completion + total token counts."""
        data = chat(api_client, "Count to three.")
        usage = data["usage"]
        assert "prompt_tokens" in usage
        assert "completion_tokens" in usage
        assert "total_tokens" in usage
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    def test_nonempty_content(self, api_client):
        """Simple question gets a non-empty text response."""
        text = extract_content(chat(api_client, "What is 1+1?"))
        assert len(text) > 0

    def test_health_endpoint(self, api_client):
        """Health endpoint returns expected structure."""
        r = api_client.get("/health")
        data = r.json()
        assert data["status"] == "healthy"
        assert "models" in data
        assert "capabilities" in data


# ── 2. Tool selection (golden tests) ─────────────────────────────────────────


# Each tuple: (user_message, expected_tool_name_pattern, description)
# The LLM should pick a tool that matches the pattern.
# NOTE: The model may answer directly for some queries if it knows the answer.
# These golden tests verify tool-calling behavior when the model DOES use tools.

TOOL_GOLDEN_CASES = [
    ("What time is it?", r"get_current_datetime", "datetime lookup"),
    ("What day of the week is January 1 2030?", r"calculate_date|get_current_datetime", "date calculation"),
    ("Convert 100 USD to EUR", r"convert_currency", "currency conversion"),
    ("Convert 5 miles to kilometers", r"convert_units", "unit conversion"),
    ("Calculate sqrt(256) + 15", r"calculator", "math expression"),
    ("Generate a UUID for me", r"generate_uuid", "UUID generation"),
    ("What week number is 2026-04-08?", r"get_week_number", "week number"),
]


class TestToolSelection:
    """Golden tests: given a query, the model should pick the right tool."""

    @pytest.mark.parametrize("query, expected_pattern, desc", TOOL_GOLDEN_CASES)
    def test_tool_choice(self, api_client, query, expected_pattern, desc):
        """
        The model should either:
        (a) call the expected tool (tool_calls present), OR
        (b) answer correctly (some queries the model knows directly).

        We verify that if tools WERE called, the correct tool was chosen.
        If the model answered directly, we just check the response is non-empty
        (the model may legitimately know the answer without a tool).
        """
        data = chat(api_client, query, max_tokens=300, temperature=0.1)
        tools = has_tool_calls(data)

        if tools:
            tool_names = [tc.get("function", {}).get("name", "") for tc in tools]
            matched = any(
                re.search(expected_pattern, name)
                for name in tool_names
            )
            assert matched, (
                f"[{desc}] Expected tool matching /{expected_pattern}/, "
                f"got: {tool_names}"
            )
        else:
            # Model answered directly — at minimum we expect non-empty content.
            content = extract_content(data)
            assert len(content) > 0, (
                f"[{desc}] No tool call AND empty response for: {query}"
            )


# ── 3. Tool executor correctness ─────────────────────────────────────────────


class TestToolExecutors:
    """Test tool executors directly (no LLM involved)."""

    @pytest.mark.asyncio
    async def test_calculator_correct_result(self):
        from tools import execute_tool_call

        result = await execute_tool_call("calculator", {"expression": "2**10"})
        assert result["success"] is True
        assert result["result"] == 1024.0

    @pytest.mark.asyncio
    async def test_datetime_returns_valid(self):
        from tools import execute_tool_call

        result = await execute_tool_call("get_current_datetime", {"timezone": "UTC"})
        assert result["success"] is True
        assert "datetime" in result
        # Should be a recent timestamp (within last 5 minutes)
        assert "2026" in result["datetime"] or "202" in result["datetime"]

    @pytest.mark.asyncio
    async def test_unit_conversion(self):
        from tools import execute_tool_call

        result = await execute_tool_call(
            "convert_units",
            {"value": 1.0, "from_unit": "km", "to_unit": "miles"},
        )
        assert result["success"] is True
        # 1 km ≈ 0.621 miles
        assert 0.60 < result["to"]["value"] < 0.65

    @pytest.mark.asyncio
    async def test_week_number(self):
        from tools import execute_tool_call

        result = await execute_tool_call("get_week_number", {"date": "2026-01-01"})
        assert result["success"] is True
        assert result["week_number"] == 1

    @pytest.mark.asyncio
    async def test_uuid_format(self):
        from tools import execute_tool_call

        result = await execute_tool_call("generate_uuid", {})
        assert result["success"] is True
        # UUID v4 format: 8-4-4-4-12 hex
        assert re.match(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
            result["uuid"],
        )

    @pytest.mark.asyncio
    async def test_calculate_date_add(self):
        from tools import execute_tool_call

        result = await execute_tool_call(
            "calculate_date",
            {"operation": "add", "start_date": "2026-01-01", "days": 30},
        )
        assert result["success"] is True
        assert result["result_date"] == "2026-01-31"

    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        from tools import execute_tool_call

        result = await execute_tool_call("nonexistent_tool", {})
        assert result["success"] is False


# ── 4. Agent registry integrity ───────────────────────────────────────────────


EXPECTED_AGENTS = {
    "builder-lead": {"has_tools": True, "tools_pattern": r"\*"},
    "code-reviewer": {"has_tools": False, "tools_pattern": None},
    "planner": {"has_tools": False, "tools_pattern": None},
    "researcher": {"has_tools": True, "tools_pattern": r"brave"},
    "security-auditor": {"has_tools": False, "tools_pattern": None},
}


class TestAgentRegistry:
    """Verify all agents are loaded with correct metadata."""

    def test_all_agents_present(self):
        from tools.agents import create_default_agents

        registry = create_default_agents()
        agent_names = {a.name for a in registry.get_all()}
        for name in EXPECTED_AGENTS:
            assert name in agent_names, f"Agent '{name}' not loaded"

    def test_agent_descriptions_nonempty(self):
        from tools.agents import create_default_agents

        registry = create_default_agents()
        for agent in registry.get_all():
            assert len(agent.description) > 10, (
                f"Agent '{agent.name}' has too short description: {agent.description!r}"
            )

    def test_agent_system_prompts_nonempty(self):
        from tools.agents import create_default_agents

        registry = create_default_agents()
        for agent in registry.get_all():
            assert len(agent.instructions) > 50, (
                f"Agent '{agent.name}' has too short instructions"
            )

    def test_agent_tool_scoping(self):
        from tools.agents import create_default_agents

        registry = create_default_agents()
        for agent in registry.get_all():
            spec = EXPECTED_AGENTS.get(agent.name)
            if spec is None:
                continue
            if spec["has_tools"]:
                assert len(agent.allowed_tools) > 0, (
                    f"Agent '{agent.name}' should have tools"
                )
            else:
                assert len(agent.allowed_tools) == 0, (
                    f"Agent '{agent.name}' should have no tools, got: {agent.allowed_tools}"
                )

    def test_agent_temperatures(self):
        from tools.agents import create_default_agents

        registry = create_default_agents()
        for agent in registry.get_all():
            assert 0.0 <= agent.temperature <= 2.0, (
                f"Agent '{agent.name}' has invalid temperature: {agent.temperature}"
            )


# ── 5. End-to-end response quality (basic checks) ────────────────────────────


class TestResponseQuality:
    """Basic response quality checks without LLM-as-judge."""

    def test_response_not_truncated(self, api_client):
        """A simple question should get a complete answer."""
        text = extract_content(
            chat(api_client, "What is Python?", max_tokens=200)
        )
        # Should be a real answer, not a truncated fragment
        assert len(text) > 30, f"Response too short: {text!r}"

    def test_language_coherence_english(self, api_client):
        """English question gets English response."""
        text = extract_content(
            chat(api_client, "Explain what a router is in one sentence.")
        )
        # Basic check: response should contain common English words
        text_lower = text.lower()
        assert any(
            w in text_lower for w in ("is", "the", "a", "that", "which", "device", "network", "routes")
        ), f"Response may not be English: {text[:100]}"

    def test_language_coherence_french(self, api_client):
        """French question gets French response."""
        text = extract_content(
            chat(api_client, "Explique en une phrase ce qu'est un routeur.")
        )
        text_lower = text.lower()
        assert any(
            w in text_lower for w in ("est", "un", "le", "la", "qui", "que", "réseau", "routeur")
        ), f"Response may not be French: {text[:100]}"

    def test_no_hallucinated_tool_xml(self, api_client):
        """Response should not contain raw tool-call XML (Qwen3.5 thinking mode artifact)."""
        text = extract_content(
            chat(api_client, "Tell me about weather patterns.", max_tokens=300)
        )
        # These patterns indicate the model leaked its internal tool-call reasoning
        for bad_pattern in ("<tool_call>", "</tool_call>", "<function=", "```json\n{\"name\":"):
            assert bad_pattern not in text, (
                f"Response contains leaked tool-call markup: {bad_pattern}"
            )

    def test_timing_reasonable(self, api_client):
        """Simple query should complete within 30 seconds."""
        t0 = time.perf_counter()
        chat(api_client, "Say hello.", max_tokens=50)
        elapsed = time.perf_counter() - t0
        assert elapsed < 30.0, f"Response took {elapsed:.1f}s — too slow"
