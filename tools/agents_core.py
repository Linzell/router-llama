"""
router-llama / tools/agents.py

Agent system for sub-agent invocation.
Loads agents from markdown files (OpenCode format).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class Agent:
    """An agent that can be invoked by the main LLM."""
    name: str
    description: str
    mode: str = "subagent"  # primary, subagent
    temperature: float = 0.1
    permission: dict[str, Any] = None
    instructions: str = ""
    allowed_tools: list[str] = None  # tool names this agent can use; None = no tools
    
    def __post_init__(self):
        if self.permission is None:
            self.permission = {}
        if self.allowed_tools is None:
            self.allowed_tools = []
    
    def to_tool_schema(self) -> dict[str, Any]:
        """Generate OpenAI-compatible tool schema for this agent."""
        return {
            "type": "function",
            "function": {
                "name": f"agent_{self.name}",
                "description": self.description[:200],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "The task or question to delegate to this agent.",
                        },
                        "context": {
                            "type": "string",
                            "description": "Additional context or constraints for the task.",
                        },
                    },
                    "required": ["task"],
                },
            },
        }


class AgentRegistry:
    """Registry for managing agents."""
    
    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}
    
    def register(self, agent: Agent) -> None:
        self._agents[agent.name] = agent
        logger.info("Registered agent: %s (mode: %s)", agent.name, agent.mode)
    
    def get(self, name: str) -> Optional[Agent]:
        return self._agents.get(name)
    
    def get_all(self) -> list[Agent]:
        return list(self._agents.values())
    
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [agent.to_tool_schema() for agent in self._agents.values()]
    
    def summary(self) -> dict[str, Any]:
        return {
            "total": len(self._agents),
            "agents": [
                {"name": a.name, "description": a.description, "mode": a.mode}
                for a in self._agents.values()
            ],
        }


def parse_agent_md(file_path: Path) -> Optional[Agent]:
    """Parse an agent from a markdown file with YAML frontmatter.

    Frontmatter fields:
      - description: Agent description (required)
      - mode: primary | subagent (default: subagent)
      - temperature: float (default: 0.1)
      - permission: dict of capability → allow/deny
      - tools: comma-separated list of tool names this agent can use
               Special value ``*`` means all tools.
    """
    import re
    
    try:
        content = file_path.read_text(encoding='utf-8')
        
        # Extract YAML frontmatter
        yaml_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
        if not yaml_match:
            return None
        
        yaml_content = yaml_match.group(1)
        body = content[yaml_match.end():].strip()
        
        # Parse frontmatter — simple key:value with support for indented
        # sub-keys (permission block).
        frontmatter: dict[str, Any] = {}
        permission: dict[str, str] = {}
        current_dict_key: Optional[str] = None

        for line in yaml_content.split('\n'):
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue

            # Detect indented sub-key (e.g. "  edit: deny" under "permission:")
            if line.startswith((' ', '\t')) and current_dict_key and ':' in stripped:
                sub_key, sub_val = stripped.split(':', 1)
                permission[sub_key.strip()] = sub_val.strip().strip('"')
                continue

            if ':' in stripped:
                key, value = stripped.split(':', 1)
                key = key.strip()
                value = value.strip().strip('"')

                # Start of a dict block (value is empty → sub-keys follow)
                if not value or value == '>':
                    current_dict_key = key
                    # Handle multi-line description (> block)
                    if value == '>':
                        frontmatter[key] = value
                    continue
                else:
                    current_dict_key = None

                frontmatter[key] = value
        
        # Collect multi-line description if present
        # The > indicator means the next indented lines form the description
        if frontmatter.get('description') == '>':
            desc_lines = []
            in_desc = False
            for line in yaml_content.split('\n'):
                if in_desc:
                    if line.startswith((' ', '\t')) and line.strip():
                        desc_lines.append(line.strip())
                    else:
                        break
                elif line.strip().startswith('description:') and '>' in line:
                    in_desc = True
            frontmatter['description'] = ' '.join(desc_lines)

        name = file_path.stem  # filename without extension
        description = frontmatter.get('description', '')
        mode = frontmatter.get('mode', 'subagent')
        
        try:
            temperature = float(frontmatter.get('temperature', 0.1))
        except (ValueError, TypeError):
            temperature = 0.1

        # Parse allowed tools list
        tools_str = frontmatter.get('tools', '').strip()
        if tools_str == '*':
            allowed_tools = ['*']  # sentinel: all tools
        elif tools_str:
            allowed_tools = [t.strip() for t in tools_str.split(',') if t.strip()]
        else:
            allowed_tools = []
        
        return Agent(
            name=name,
            description=description,
            mode=mode,
            temperature=temperature,
            permission=permission,
            instructions=body,
            allowed_tools=allowed_tools,
        )
        
    except Exception as exc:
        logger.error("Failed to parse agent %s: %s", file_path.name, exc)
        return None


def load_agents_from_path(path: str) -> AgentRegistry:
    """Load all agents from a directory."""
    registry = AgentRegistry()
    agents_path = Path(path)
    
    if not agents_path.exists():
        logger.warning("Agents path does not exist: %s", path)
        return registry
    
    for file_path in agents_path.glob("*.md"):
        if file_path.name.startswith("_"):
            continue
        
        agent = parse_agent_md(file_path)
        if agent:
            registry.register(agent)
            logger.info("Loaded agent: %s", agent.name)
    
    return registry


def create_default_agents() -> AgentRegistry:
    """Create default agents from built-in directory."""
    import os
    builtin_path = os.path.join(os.path.dirname(__file__), "agents")
    return load_agents_from_path(builtin_path)