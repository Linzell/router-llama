"""
router-llama / tools/__init__.py

Tool calling system for LLM function execution.

This module provides:
- Auto-discovered tool definitions (from tools/ directory)
- Tool executors (Python functions)
- Tool registry for managing available tools
- Auto-injection logic for requests without tools

Usage:
    from tools import ToolRegistry, execute_tool_call

    registry = ToolRegistry()
    tools_schema = registry.get_all_tools_schema()
    result = await execute_tool_call(tool_name, arguments)

Adding new tools:
    1. Create a new .py file in the tools/ directory
    2. Define TOOL_<NAME> (tool schema) and async execute() function
    3. Tool will be auto-discovered and available
"""

# Import auto-discovered plugins
from .plugins import AVAILABLE_TOOLS as _AVAILABLE_TOOLS
from .plugins import TOOL_EXECUTORS as _TOOL_EXECUTORS

# Re-export for backward compatibility
from .definitions import get_tool_schema
from .executors import execute_tool_call
from .handler import (
    ToolCallHandler,
    handle_tool_calls,
    inject_tools,
    should_inject_tools,
)
from .registry import ToolRegistry

# Override definitions with auto-discovered ones
AVAILABLE_TOOLS = _AVAILABLE_TOOLS

__all__ = [
    "AVAILABLE_TOOLS",
    "get_tool_schema",
    "execute_tool_call",
    "ToolRegistry",
    "ToolCallHandler",
    "handle_tool_calls",
    "inject_tools",
    "should_inject_tools",
    "_TOOL_EXECUTORS",  # Internal use
]
