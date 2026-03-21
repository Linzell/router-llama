"""
router-llama / tests/test_tools.py

Tool module unit tests.
"""

import pytest
from tools import ToolRegistry, execute_tool_call, inject_tools, should_inject_tools
from tools.definitions import AVAILABLE_TOOLS, get_tool_names, get_tool_schema
from tools.handler import _merge_tool_lists

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def registry():
    return ToolRegistry(
        auto_enable_datetime=True,
        auto_enable_search=False,  # no API key in CI
        auto_enable_calculator=True,
        auto_enable_utilities=True,
    )


# ── Executors ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_current_datetime_utc():
    result = await execute_tool_call("get_current_datetime", {})
    assert result["success"] is True
    for key in ("datetime", "date", "time", "day_of_week", "timezone"):
        assert key in result


@pytest.mark.asyncio
async def test_get_current_datetime_bad_tz():
    result = await execute_tool_call("get_current_datetime", {"timezone": "Fake/Zone"})
    assert result["success"] is False
    assert "Unknown timezone" in result["error"]


@pytest.mark.asyncio
async def test_calculator_basic():
    result = await execute_tool_call("calculator", {"expression": "2 + 2"})
    assert result["success"] is True
    assert result["result"] == 4.0


@pytest.mark.asyncio
async def test_calculator_complex():
    result = await execute_tool_call("calculator", {"expression": "sqrt(144) + 2**8"})
    assert result["success"] is True
    assert result["result"] == 268.0


@pytest.mark.asyncio
async def test_calculator_invalid():
    result = await execute_tool_call("calculator", {"expression": "invalid!!"})
    assert result["success"] is False


@pytest.mark.asyncio
async def test_generate_uuid():
    result = await execute_tool_call("generate_uuid", {})
    assert result["success"] is True
    assert len(result["uuid"]) == 36


@pytest.mark.asyncio
async def test_unknown_tool():
    result = await execute_tool_call("nonexistent", {})
    assert result["success"] is False
    assert "Unknown tool" in result["error"]


# ── Registry ──────────────────────────────────────────────────────────────────


def test_registry_enabled_tools(registry):
    enabled = registry.get_enabled_tools()
    assert "get_current_datetime" in enabled
    assert "calculator" in enabled
    assert "generate_uuid" in enabled
    # removed redundant tools
    assert "get_current_date" not in enabled
    assert "get_current_time" not in enabled
    # search needs API key
    assert "brave_web_search" not in enabled


def test_registry_enable_disable(registry):
    registry.disable_tool("calculator")
    assert not registry.is_enabled("calculator")
    registry.enable_tool("calculator")
    assert registry.is_enabled("calculator")


def test_registry_schema_shape(registry):
    schemas = registry.get_enabled_tools_schema()
    assert len(schemas) > 0
    assert all(s.get("type") == "function" for s in schemas)
    assert all("function" in s for s in schemas)


def test_registry_summary(registry):
    s = registry.summary()
    assert {"total_available", "enabled", "disabled", "enabled_tools"} <= s.keys()


# ── Tool injection ────────────────────────────────────────────────────────────


def test_inject_no_client_tools(registry):
    """No client tools → inject router tools."""
    body = {"messages": []}
    updated = inject_tools(body, registry)
    assert "tools" in updated
    assert len(updated["tools"]) > 0
    assert updated["tool_choice"] == "auto"


def test_inject_does_not_touch_client_tools(registry):
    """When client already sends tools, router must not inject anything.

    Client apps (OpenCode, MCP clients, …) own their execution pipeline.
    Injecting router tools would produce tool calls the client cannot execute.
    """
    client_tool = {"type": "function", "function": {"name": "my_custom_tool"}}
    body = {"messages": [], "tools": [client_tool]}
    updated = inject_tools(body, registry)
    # Body must be returned unchanged
    assert updated is body or updated == body
    names = [t["function"]["name"] for t in updated["tools"]]
    assert "my_custom_tool" in names  # client tool preserved
    assert "get_current_datetime" not in names  # router tool NOT injected
    assert "calculator" not in names  # router tool NOT injected


def test_inject_client_tool_no_duplicate(registry):
    """Client sends a tool with the same name as a router tool — no injection at all."""
    override = {"type": "function", "function": {"name": "calculator"}}
    body = {"messages": [], "tools": [override]}
    updated = inject_tools(body, registry)
    calc_entries = [
        t for t in updated["tools"] if t["function"]["name"] == "calculator"
    ]
    assert len(calc_entries) == 1  # exactly one entry, not two
    assert calc_entries[0] is override  # client's version is the one kept


def test_inject_disable_flag(registry):
    """disable_tools=true must suppress all injection."""
    body = {"messages": [], "disable_tools": True}
    updated = inject_tools(body, registry)
    assert "tools" not in updated


def test_should_inject_tools_no_client_tools(registry):
    """No client tools → router should inject."""
    assert should_inject_tools({"messages": []}, registry) is True


def test_should_inject_tools_with_client_tools(registry):
    """Client already sent tools → router must NOT inject."""
    client_tool = {"type": "function", "function": {"name": "bash"}}
    assert (
        should_inject_tools({"messages": [], "tools": [client_tool]}, registry) is False
    )


def test_should_inject_tools_disabled(registry):
    assert should_inject_tools({"disable_tools": True}, registry) is False


def test_merge_tool_lists():
    router = [{"type": "function", "function": {"name": "calculator"}}]
    client = [{"type": "function", "function": {"name": "my_tool"}}]
    merged = _merge_tool_lists(client, router)
    names = [t["function"]["name"] for t in merged]
    assert names == ["my_tool", "calculator"]  # client first


def test_merge_tool_lists_override():
    router = [
        {
            "type": "function",
            "function": {"name": "calculator", "description": "router version"},
        }
    ]
    client = [
        {
            "type": "function",
            "function": {"name": "calculator", "description": "client version"},
        }
    ]
    merged = _merge_tool_lists(client, router)
    assert len(merged) == 1
    assert merged[0]["function"]["description"] == "client version"


# ── Definitions ───────────────────────────────────────────────────────────────


def test_available_tools_set():
    names = get_tool_names()
    assert "get_current_datetime" in names
    assert "brave_web_search" in names
    assert "brave_news_search" in names
    assert "calculator" in names
    assert "generate_uuid" in names
    # removed
    assert "get_current_date" not in names
    assert "get_current_time" not in names


def test_get_tool_schema_ok():
    schema = get_tool_schema("calculator")
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "calculator"


def test_get_tool_schema_missing():
    with pytest.raises(KeyError):
        get_tool_schema("does_not_exist")


# ── System Prompt Builder ─────────────────────────────────────────────────────


def test_build_tool_prompt_contains_tools():
    from routers.chat import _build_tool_system_prompt

    result = _build_tool_system_prompt(["get_current_datetime", "calculator"])
    assert "get_current_datetime" in result
    assert "calculator" in result
    assert "Tools" in result


def test_build_tool_prompt_empty():
    from routers.chat import _build_tool_system_prompt

    assert _build_tool_system_prompt([]) == ""


def test_build_tool_prompt_footer():
    from routers.chat import _build_tool_system_prompt

    result = _build_tool_system_prompt(["calculator"])
    assert "never guess real-time data" in result
    assert "no raw JSON" in result
    assert "Chain tools" in result


# ── Geolocation ───────────────────────────────────────────────────────────────


def test_location_in_available_tools():
    from tools.definitions import get_tool_names

    assert "get_user_location" in get_tool_names()


def test_location_schema_shape():
    schema = get_tool_schema("get_user_location")
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "get_user_location"
    # ip param is optional — required list must be empty
    assert fn["parameters"]["required"] == []


@pytest.mark.asyncio
async def test_location_no_ip_no_context():
    """No IP in args and no context → graceful error, no exception."""
    from tools.context import clear_request_context

    clear_request_context()
    result = await execute_tool_call("get_user_location", {})
    assert result["success"] is False
    assert "No IP" in result["error"]


@pytest.mark.asyncio
async def test_location_private_ip():
    result = await execute_tool_call("get_user_location", {"ip": "192.168.1.10"})
    assert result["success"] is False
    assert "private" in result["error"].lower()


@pytest.mark.asyncio
async def test_location_localhost():
    result = await execute_tool_call("get_user_location", {"ip": "127.0.0.1"})
    assert result["success"] is False


def test_context_roundtrip():
    from tools.context import clear_request_context, get_client_ip, set_request_context

    set_request_context(client_ip="1.2.3.4")
    assert get_client_ip() == "1.2.3.4"
    clear_request_context()
    assert get_client_ip() is None


def test_location_registry_enabled_by_default():
    import os

    # Ensure GEOIP_ENABLED is not set to false
    os.environ.pop("GEOIP_ENABLED", None)
    reg = ToolRegistry(
        auto_enable_location=True,
        auto_enable_search=False,
        auto_enable_calculator=False,
        auto_enable_utilities=False,
    )
    assert "get_user_location" in reg.get_enabled_tools()


def test_location_registry_disabled_via_env():
    import os

    os.environ["GEOIP_ENABLED"] = "false"
    reg = ToolRegistry(
        auto_enable_location=True,
        auto_enable_search=False,
        auto_enable_calculator=False,
        auto_enable_utilities=False,
    )
    assert "get_user_location" not in reg.get_enabled_tools()
    os.environ.pop("GEOIP_ENABLED")


def test_location_prompt_label():
    reg = ToolRegistry(
        auto_enable_datetime=False,
        auto_enable_location=True,
        auto_enable_search=False,
        auto_enable_calculator=False,
        auto_enable_utilities=False,
    )
    prompt = reg.build_system_prompt()
    assert "get_user_location" in prompt
    assert "near me" in prompt
