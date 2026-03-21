"""
Router-Llama Tools - Auto-discovered tools

Each tool is a separate module containing:
- TOOL_<NAME>: Tool definition in OpenAI function calling format
- execute(): Async function to execute the tool

Tools are auto-discovered and can be added by creating a new .py file in this directory.
"""

from importlib import import_module
from pathlib import Path
from typing import Any

# Auto-discover all tool modules
_TOOL_MODULES = {}

for module_path in Path(__file__).parent.glob("*.py"):
    if module_path.stem.startswith("_") or module_path.stem == "context":
        continue

    try:
        module = import_module(f".{module_path.stem}", package=__name__)
        _TOOL_MODULES[module_path.stem] = module
    except Exception:
        pass


# Auto-build AVAILABLE_TOOLS from discovered modules
AVAILABLE_TOOLS: dict[str, dict[str, Any]] = {}
TOOL_EXECUTORS: dict[str, Any] = {}

for name, module in _TOOL_MODULES.items():
    # Look for tool definition (TOOL_*)
    for attr_name in dir(module):
        if attr_name.startswith("TOOL_"):
            tool_name = attr_name[5:].lower()  # Remove 'TOOL_' prefix
            AVAILABLE_TOOLS[tool_name] = getattr(module, attr_name)

    # Look for execute function
    if hasattr(module, "execute"):
        # Try to infer tool name from module name
        tool_name = name.lower()
        if tool_name == "week":
            tool_name = "get_week_number"
        elif tool_name == "date":
            tool_name = "calculate_date"
        elif tool_name == "units":
            tool_name = "convert_units"
        elif tool_name == "currency":
            tool_name = "convert_currency"
        elif tool_name == "timezone":
            tool_name = "convert_timezone"
        elif tool_name == "location":
            tool_name = "get_user_location"
        TOOL_EXECUTORS[tool_name] = module.execute


__all__ = ["AVAILABLE_TOOLS", "TOOL_EXECUTORS", "_TOOL_MODULES"]
