"""
router-llama / tools/registry.py

Tool registry for managing available tools and their configuration.

The ToolRegistry is responsible for:
- Managing which tools are enabled/disabled
- Providing tool schemas for LLM requests
- Validating tool availability
- Building the compact system-prompt snippet for the LLM
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from .plugins import AVAILABLE_TOOLS, TOOL_EXECUTORS

# Short per-tool labels used in the compact system-prompt snippet.
_TOOL_LABELS: dict[str, str] = {
    "get_current_datetime": "date+time",
    "get_user_location": "user's city+coordinates — call BEFORE any 'near me', weather, or local search",
    "brave_web_search": "current web info",
    "brave_news_search": "recent news",
    "calculator": "math/arithmetic",
    "generate_uuid": "unique IDs",
    "get_weather": "weather forecast by coordinates",
    "convert_currency": "currency conversion with current rates",
    "convert_units": "unit conversion (length, weight, temperature, volume, area, speed)",
    "convert_timezone": "time zone conversion",
    "calculate_date": "add/subtract days from dates, calculate differences",
    "get_week_number": "ISO week number for any date",
}

logger = logging.getLogger(__name__)


def get_tool_names() -> list[str]:
    """Sorted list of available tool names."""
    return sorted(AVAILABLE_TOOLS.keys())


def get_all_tools_schema() -> list[dict[str, Any]]:
    """All tool schemas as a list (for injection into LLM requests)."""
    return list(AVAILABLE_TOOLS.values())


class ToolRegistry:
    """
    Central registry for managing LLM tools.

    The registry controls which tools are available for LLM function calling,
    handles tool configuration, and provides schemas for injection into requests.

    Usage:
        registry = ToolRegistry()
        registry.enable_tool("get_current_datetime")
        registry.disable_tool("calculator")

        # Get all enabled tools for LLM request
        tools_schema = registry.get_enabled_tools_schema()

        # Check if a specific tool is available
        if registry.is_enabled("brave_web_search"):
            # Tool is available
            pass
    """

    def __init__(
        self,
        *,
        auto_enable_datetime: bool = True,
        auto_enable_location: bool = True,
        auto_enable_search: bool = True,
        auto_enable_calculator: bool = True,
        auto_enable_utilities: bool = True,
        auto_enable_weather: bool = True,
        auto_enable_conversion: bool = True,
    ) -> None:
        """
        Initialize the tool registry.

        Args:
            auto_enable_datetime: Auto-enable date/time tools (default: True)
            auto_enable_location: Auto-enable geolocation tool (default: True)
            auto_enable_search: Auto-enable search tools (default: True)
            auto_enable_calculator: Auto-enable calculator tool (default: True)
            auto_enable_utilities: Auto-enable utility tools (default: True)
            auto_enable_weather: Auto-enable weather tool (default: True)
            auto_enable_conversion: Auto-enable conversion tools (default: True)
        """
        self._enabled_tools: set[str] = set()
        self._config: dict[str, dict[str, Any]] = {}

        # Auto-enable tools based on configuration
        if auto_enable_datetime:
            self.enable_tool("get_current_datetime")

        # Geolocation tool — enabled by default, can be disabled via env
        if auto_enable_location and os.getenv("GEOIP_ENABLED", "true").lower() not in (
            "0",
            "false",
            "no",
            "off",
        ):
            self.enable_tool("get_user_location")
            logger.info("Geolocation tool enabled (ipapi.co, free tier)")
        elif auto_enable_location:
            logger.info("Geolocation tool disabled (GEOIP_ENABLED=false)")

        if auto_enable_calculator:
            self.enable_tool("calculator")

        if auto_enable_utilities:
            self.enable_tool("generate_uuid")

        # Weather tool — enabled by default (Open-Meteo, no API key required)
        if auto_enable_weather:
            self.enable_tool("get_weather")
            logger.info("Weather tool enabled (Open-Meteo, free)")

        # Conversion tools — enabled by default (no API key required)
        if auto_enable_conversion:
            self.enable_tool("convert_currency")
            self.enable_tool("convert_units")
            self.enable_tool("convert_timezone")
            self.enable_tool("calculate_date")
            self.enable_tool("get_week_number")
            logger.info("Conversion tools enabled (free)")

        # Search tools require BRAVE_API_KEY - only enable if configured
        if auto_enable_search and os.getenv("BRAVE_API_KEY"):
            self.enable_tool("brave_web_search")
            self.enable_tool("brave_news_search")
            logger.info("Brave Search tools enabled (BRAVE_API_KEY found)")
        elif auto_enable_search:
            logger.warning(
                "Brave Search tools NOT enabled - BRAVE_API_KEY not set. "
                "Set BRAVE_API_KEY in environment to enable web search."
            )

    def enable_tool(self, tool_name: str) -> None:
        """
        Enable a specific tool.

        Args:
            tool_name: Name of the tool to enable

        Raises:
            KeyError: If tool_name is not a valid tool
        """
        if tool_name not in AVAILABLE_TOOLS:
            available = ", ".join(get_tool_names())
            raise KeyError(f"Unknown tool: {tool_name}. Available tools: {available}")

        self._enabled_tools.add(tool_name)
        logger.debug(f"Tool enabled: {tool_name}")

    def disable_tool(self, tool_name: str) -> None:
        """
        Disable a specific tool.

        Args:
            tool_name: Name of the tool to disable
        """
        self._enabled_tools.discard(tool_name)
        logger.debug(f"Tool disabled: {tool_name}")

    def is_enabled(self, tool_name: str) -> bool:
        """
        Check if a tool is currently enabled.

        Args:
            tool_name: Name of the tool to check

        Returns:
            True if the tool is enabled, False otherwise
        """
        return tool_name in self._enabled_tools

    def get_enabled_tools(self) -> list[str]:
        """
        Get list of all enabled tool names.

        Returns:
            List of enabled tool names
        """
        return sorted(self._enabled_tools)

    def get_enabled_tools_schema(self) -> list[dict[str, Any]]:
        """
        Get OpenAI-compatible tool schemas for all enabled tools.

        This is the primary method for getting tools to inject into LLM requests.

        Returns:
            List of tool schema dictionaries in OpenAI format
        """
        schemas = []
        for tool_name in self._enabled_tools:
            if tool_name in AVAILABLE_TOOLS:
                schemas.append(AVAILABLE_TOOLS[tool_name])

        return schemas

    def get_all_tools_schema(self) -> list[dict[str, Any]]:
        """
        Get schemas for ALL available tools, regardless of enabled status.

        Returns:
            List of all tool schema dictionaries
        """
        return get_all_tools_schema()

    def build_system_prompt(self) -> str:
        """Return a compact tool-use block to append to the system prompt.

        Lists only the currently-enabled tools, one line each.
        Returns an empty string when no tools are enabled.

        Example output::

            Tools — call when needed; never guess real-time data:
            - calculator: math/arithmetic
            - get_current_datetime: date+time
            Use results directly; no raw JSON. Chain tools for multi-step queries.
        """
        enabled = self.get_enabled_tools()
        if not enabled:
            return ""
        lines = ["Tools — call when needed; never guess real-time data:"]
        for name in enabled:  # already sorted by get_enabled_tools()
            label = _TOOL_LABELS.get(name, name)
            lines.append(f"- {name}: {label}")
        lines.append(
            "Use results directly; no raw JSON. Chain tools for multi-step queries."
        )
        return "\n".join(lines)

    def enable_all(self) -> None:
        """
        Enable all available tools.

        Note: Some tools may not work if required environment variables
        are not set (e.g., BRAVE_API_KEY for search tools).
        """
        for tool_name in get_tool_names():
            self._enabled_tools.add(tool_name)
        logger.info(f"All tools enabled ({len(self._enabled_tools)} tools)")

    def disable_all(self) -> None:
        """Disable all tools."""
        self._enabled_tools.clear()
        logger.info("All tools disabled")

    def set_tool_config(self, tool_name: str, config: dict[str, Any]) -> None:
        """
        Set configuration for a specific tool.

        Args:
            tool_name: Name of the tool to configure
            config: Configuration dictionary

        Example:
            registry.set_tool_config("brave_web_search", {
                "default_count": 10,
                "timeout": 30.0
            })
        """
        if tool_name not in AVAILABLE_TOOLS:
            logger.warning(f"Setting config for unknown tool: {tool_name}")

        self._config[tool_name] = config
        logger.debug(f"Config set for tool: {tool_name}")

    def get_tool_config(self, tool_name: str) -> Optional[dict[str, Any]]:
        """
        Get configuration for a specific tool.

        Args:
            tool_name: Name of the tool

        Returns:
            Configuration dictionary or None if not configured
        """
        return self._config.get(tool_name)

    def summary(self) -> dict[str, Any]:
        """Summary of registry state for health checks and logging."""
        total_tools = len(AVAILABLE_TOOLS)
        enabled_tools = len(self._enabled_tools)
        return {
            "total_available": total_tools,
            "enabled": enabled_tools,
            "disabled": total_tools - enabled_tools,
            "enabled_tools": self.get_enabled_tools(),
            "dependencies": {
                "brave_search": bool(os.getenv("BRAVE_API_KEY")),
                "geolocation": os.getenv("GEOIP_ENABLED", "true").lower()
                not in ("0", "false", "no", "off"),
            },
        }

    def __repr__(self) -> str:
        """String representation of the registry."""
        enabled_count = len(self._enabled_tools)
        total_count = len(AVAILABLE_TOOLS)
        return f"<ToolRegistry enabled={enabled_count}/{total_count}>"

    @classmethod
    def from_env(cls) -> ToolRegistry:
        """
        Create a ToolRegistry from environment variables.

        Supports the following environment variables:
        - TOOLS_ENABLE_DATETIME: Enable datetime tools (default: true)
        - TOOLS_ENABLE_SEARCH: Enable search tools (default: true)
        - TOOLS_ENABLE_CALCULATOR: Enable calculator (default: true)
        - TOOLS_ENABLE_UTILITIES: Enable utility tools (default: true)
        - TOOLS_ENABLE_ALL: Enable all tools regardless of other settings

        Returns:
            Configured ToolRegistry instance
        """

        def env_bool(key: str, default: bool = True) -> bool:
            """Parse boolean from environment variable."""
            value = os.getenv(key, "").strip().lower()
            if not value:
                return default
            return value in ("1", "true", "yes", "on")

        # Check if we should enable all tools
        enable_all = env_bool("TOOLS_ENABLE_ALL", False)

        if enable_all:
            registry = cls(
                auto_enable_datetime=True,
                auto_enable_location=True,
                auto_enable_search=True,
                auto_enable_calculator=True,
                auto_enable_utilities=True,
            )
            registry.enable_all()
            logger.info("ToolRegistry: All tools enabled (TOOLS_ENABLE_ALL=true)")
        else:
            registry = cls(
                auto_enable_datetime=env_bool("TOOLS_ENABLE_DATETIME", True),
                auto_enable_location=env_bool("TOOLS_ENABLE_LOCATION", True),
                auto_enable_search=env_bool("TOOLS_ENABLE_SEARCH", True),
                auto_enable_calculator=env_bool("TOOLS_ENABLE_CALCULATOR", True),
                auto_enable_utilities=env_bool("TOOLS_ENABLE_UTILITIES", True),
            )
            logger.info(
                f"ToolRegistry: {len(registry.get_enabled_tools())} tools enabled"
            )

        return registry
