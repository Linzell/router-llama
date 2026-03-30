# Direct imports from skill source files, bypassing package init

import importlib.util
import os
import sys

# Get the tools directory path
_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_skills_src = os.path.join(_tools_dir, "skills.py")
_agents_src = os.path.join(_tools_dir, "agents.py")

# Load skills module from file directly (not through package)
_spec = importlib.util.spec_from_file_location("tools.skills", _skills_src)
_skills_module = importlib.util.module_from_spec(_spec)
sys.modules["tools.skills"] = _skills_module  # Register in sys.modules BEFORE exec
_spec.loader.exec_module(_skills_module)

# Load agents module from file directly (not through package)
_spec2 = importlib.util.spec_from_file_location("tools.agents", _agents_src)
_agents_module = importlib.util.module_from_spec(_spec2)
sys.modules["tools.agents"] = _agents_module  # Register in sys.modules BEFORE exec
_spec2.loader.exec_module(_agents_module)

# Export the needed items
Skill = _skills_module.Skill
SkillRegistry = _skills_module.SkillRegistry
load_all_skills = _skills_module.load_all_skills
get_default_handler = _skills_module.get_default_handler
download_popular_skills = _skills_module.download_popular_skills
parse_skill_md = _skills_module.parse_skill_md

Agent = _agents_module.Agent
AgentRegistry = _agents_module.AgentRegistry
create_default_agents = _agents_module.create_default_agents
load_agents_from_path = _agents_module.load_agents_from_path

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