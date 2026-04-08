# tools/agents/__init__.py
#
# This package doubles as both the agent markdown directory (*.md files)
# and the Python namespace for the Agent dataclass / AgentRegistry.
#
# The actual implementation lives in tools/agents_core.py (renamed from
# the former tools/agents.py to avoid the file-vs-directory conflict).
# We re-export everything so callers can continue using:
#
#     from tools.agents import Agent, AgentRegistry, create_default_agents

from tools.agents_core import (  # noqa: F401
    Agent,
    AgentRegistry,
    create_default_agents,
    load_agents_from_path,
    parse_agent_md,
)

__all__ = [
    "Agent",
    "AgentRegistry",
    "create_default_agents",
    "load_agents_from_path",
    "parse_agent_md",
]
