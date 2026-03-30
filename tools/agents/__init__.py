# Direct imports from agents source file, bypassing package init

import importlib.util
import os

# Get the tools directory path
_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_agents_src = os.path.join(_tools_dir, "agents.py")

# Load agents module from file directly (not through package)
_spec = importlib.util.spec_from_file_location("tools.agents_src", _agents_src)
_agents_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_agents_module)

# Export the needed items
Agent = _agents_module.Agent
AgentRegistry = _agents_module.AgentRegistry
create_default_agents = _agents_module.create_default_agents
load_agents_from_path = _agents_module.load_agents_from_path

__all__ = [
    "Agent",
    "AgentRegistry",
    "create_default_agents",
    "load_agents_from_path",
]