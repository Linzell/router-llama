# tools/skills/__init__.py
#
# This package doubles as both the skill directory (builtins/*.md)
# and the Python namespace for the Skill / SkillRegistry classes.
#
# The actual implementation lives in tools/skills.py (loaded via importlib
# because Python's package resolution prefers the directory over the file).
# Agent re-exports come from tools/agents_core.py for the same reason.

import importlib.util
import os
import sys

# Get the tools directory path
_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_skills_src = os.path.join(_tools_dir, "skills.py")
_agents_src = os.path.join(_tools_dir, "agents_core.py")

# Load skills module from file directly (not through package)
_spec = importlib.util.spec_from_file_location("tools._skills_impl", _skills_src)
_skills_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_skills_module)

# Export the needed items from skills
Skill = _skills_module.Skill
SkillRegistry = _skills_module.SkillRegistry
load_all_skills = _skills_module.load_all_skills
get_default_handler = _skills_module.get_default_handler
download_popular_skills = _skills_module.download_popular_skills
parse_skill_md = _skills_module.parse_skill_md

# Agent re-exports (convenience — callers can also use tools.agents directly)
from tools.agents import (  # noqa: F401, E402
    Agent,
    AgentRegistry,
    create_default_agents,
    load_agents_from_path,
)

__all__ = [
    # Skills
    "Skill",
    "SkillRegistry",
    "load_all_skills",
    "get_default_handler",
    "download_popular_skills",
    "parse_skill_md",
    # Agents
    "Agent",
    "AgentRegistry",
    "create_default_agents",
    "load_agents_from_path",
]
