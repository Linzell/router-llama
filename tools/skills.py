"""
router-llama / tools/skills.py

Skill system for dynamic agent/tool invocation.
Skills are modular, reusable components that can be invoked by the main agent.

Auto-discovery:
    Skills are auto-discovered from:
    1. Built-in skills in tools/skills/builtins/
    2. Custom skills directory (configurable via SKILLS_PATH env var)
    
    To add a skill, create a Python file with a `register_skill()` function
    that returns a Skill instance.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)


SkillHandler = Callable[..., Awaitable[dict[str, Any]]]


class Skill:
    """
    A skill is a modular component that the main agent can invoke.
    
    Unlike static tools, skills are:
    - Self-contained with their own system prompt
    - Can have multiple internal tools
    - Can execute complex multi-step workflows
    - Dynamically registrable
    
    Example:
        skill = Skill(
            name="research",
            description="Research topics on the web",
            instructions="You are a research assistant...",
            tools=["brave_web_search"],
            handler=my_handler,
        )
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        instructions: str = "",
        tools: Optional[list[str]] = None,
        handler: Optional[SkillHandler] = None,
        llm_endpoint_index: Optional[int] = None,
    ) -> None:
        self.name = name
        self.description = description
        self.instructions = instructions
        self.tools = tools or []
        self.handler = handler
        self.llm_endpoint_index = llm_endpoint_index
    
    def to_tool_schema(self) -> dict[str, Any]:
        """Generate OpenAI-compatible tool schema for this skill."""
        return {
            "type": "function",
            "function": {
                "name": f"skill_{self.name}",
                "description": self.description[:200],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "The input or task for this skill.",
                        },
                        "context": {
                            "type": "string",
                            "description": "Optional additional context.",
                        },
                    },
                    "required": ["input"],
                },
            },
        }
    
    async def execute(self, input: str, context: Optional[str] = None, **kwargs) -> dict[str, Any]:
        """Execute the skill with given input."""
        if self.handler is not None:
            return await self.handler(input=input, context=context, **kwargs)
        
        # Use default handler based on skill name
        default_handler = get_default_handler(self.name)
        if default_handler is not None:
            return await default_handler(input=input, context=context, **kwargs)
        
        # Fallback if no handler found
        return {
            "success": True,
            "skill_invoked": True,
            "skill_name": self.name,
            "instructions": self.instructions,
            "input": input,
            "context": context,
            "note": "Skill loaded but no handler available. Use instructions to process.",
        }
    
    def __repr__(self) -> str:
        tools_preview = ", ".join(self.tools[:3]) + ("..." if len(self.tools) > 3 else "")
        return f"<Skill {self.name} tools=[{tools_preview}]>"


class SkillRegistry:
    """
    Registry for managing skills dynamically.
    
    Skills can be registered at runtime and are exposed as tools
    to the main LLM. The main agent can invoke skills by calling
    them as tools.
    """
    
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}
    
    def register(self, skill: Skill) -> None:
        """Register a skill."""
        if skill.name in self._skills:
            logger.warning("Skill '%s' already registered, overwriting", skill.name)
        self._skills[skill.name] = skill
        logger.info("Registered skill: %s", skill.name)
    
    def unregister(self, name: str) -> bool:
        """Unregister a skill by name."""
        if name in self._skills:
            del self._skills[name]
            logger.info("Unregistered skill: %s", name)
            return True
        return False
    
    def get(self, name: str) -> Optional[Skill]:
        """Get a skill by name."""
        return self._skills.get(name)
    
    def get_all(self) -> list[Skill]:
        """Get all registered skills."""
        return list(self._skills.values())
    
    def get_tool_schemas(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        """Get tool schemas for all registered skills."""
        skills = list(self._skills.values())
        if limit and limit > 0:
            skills = skills[:limit]
        return [skill.to_tool_schema() for skill in skills]
    
    def is_registered(self, name: str) -> bool:
        """Check if a skill is registered."""
        return name in self._skills
    
    def summary(self) -> dict[str, Any]:
        """Summary of registered skills."""
        return {
            "total": len(self._skills),
            "skills": [
                {
                    "name": skill.name,
                    "description": skill.description,
                    "tools": skill.tools,
                }
                for skill in self._skills.values()
            ],
        }


def parse_skill_md(content: str) -> tuple[dict[str, Any], str]:
    """
    Parse SKILL.md content into frontmatter and body.
    
    SKILL.md format (agentskills.io standard):
        ---
        name: skill-name
        description: Brief description of what this skill does. Use when...
        license: Apache-2.0
        compatibility: Requires Python 3.14+ and uv
        metadata:
          author: example-org
          version: "1.0"
        allowed-tools: Bash(git:*) Read
        ---
        
        # Skill Title
        
        Detailed instructions...
    """
    import re
    
    # Check for YAML frontmatter
    yaml_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
    
    if yaml_match:
        yaml_content = yaml_match.group(1)
        body = content[yaml_match.end():]
        
        # Parse YAML frontmatter
        frontmatter = {}
        metadata = {}
        in_metadata = False
        metadata_indent = 0
        
        for line in yaml_content.split('\n'):
            line = line.strip()
            
            # Handle metadata block
            if line.startswith('metadata:'):
                in_metadata = True
                metadata_indent = len(line) - len(line.lstrip()) + 2
                continue
            elif in_metadata:
                # Check if we've left the metadata block
                if line and not line[0].isspace():
                    in_metadata = False
                else:
                    # Parse metadata key: value
                    if ':' in line:
                        k, v = line.split(':', 1)
                        k = k.strip()
                        v = v.strip().strip('"')
                        metadata[k] = v
                    continue
            
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                # Handle array values (e.g., tags: [tag1, tag2])
                if value.startswith('[') and value.endswith(']'):
                    value = [v.strip().strip('"') for v in value[1:-1].split(',') if v.strip()]
                # Handle dictionary-like (simple key: value pairs)
                elif value.startswith('{') and value.endswith('}'):
                    # Simplified: treat as string for now
                    pass
                # Handle quoted strings
                elif value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                
                frontmatter[key] = value
        
        # Add metadata if present
        if metadata:
            frontmatter['metadata'] = metadata
        
        return frontmatter, body
    
    # No frontmatter - treat entire content as body
    return {}, content


def validate_skill_name(name: str) -> bool:
    """
    Validate skill name according to agentskills.io spec.
    
    Rules:
    - Max 64 characters
    - Lowercase letters (a-z), numbers (0-9), and hyphens (-) only
    - Must not start or end with hyphen
    - Must not contain consecutive hyphens (--)
    
    Note: We allow underscores as many community skills use them.
    """
    import re
    if not name or len(name) > 64:
        return False
    if name.startswith('-') or name.endswith('-'):
        return False
    if '--' in name:
        return False
    # Allow a-z, 0-9, hyphens, and underscores (community compatibility)
    return bool(re.match(r'^[a-z0-9_-]+$', name))


def load_skill_from_folder(folder_path: Path) -> Optional[Skill]:
    """
    Load a skill from a folder containing SKILL.md.
    
    Expected structure:
        skill-name/
        ├── SKILL.md        # Required: skill definition
        ├── scripts/        # Optional: executable scripts
        ├── references/     # Optional: reference docs
        └── assets/         # Optional: assets
    """
    skill_md_path = folder_path / "SKILL.md"
    
    if not skill_md_path.exists():
        return None
    
    try:
        content = skill_md_path.read_text(encoding='utf-8')
        frontmatter, body = parse_skill_md(content)
        
        name = frontmatter.get('name', folder_path.name)
        description = frontmatter.get('description', '')
        version = frontmatter.get('version', '1.0.0')
        author = frontmatter.get('author', '')
        tags = frontmatter.get('tags', [])
        
        # Extract "when to use" from description
        # Often description ends with "Use when..." pattern
        instructions = body.strip() if body.strip() else description
        
        # Check for scripts folder
        scripts_folder = folder_path / "scripts"
        has_scripts = scripts_folder.exists() and any(scripts_folder.iterdir())
        
        # Validate name according to agentskills.io spec
        if not validate_skill_name(name):
            logger.debug("Invalid skill name '%s' in %s, using folder name instead", 
                         name, folder_path.name)
            name = folder_path.name
        
        # Extract metadata from frontmatter
        metadata = frontmatter.get('metadata', {})
        compatibility = frontmatter.get('compatibility', '')
        license = frontmatter.get('license', '')
        
        skill = Skill(
            name=name,
            description=description,
            instructions=instructions,
            tools=[],  # SKILL.md doesn't specify tools directly - uses allowed-tools
            handler=None,  # Will use default handler
        )

        logger.debug("Loaded SKILL.md skill: %s", name)
        return skill
        
    except Exception as exc:
        logger.error("Failed to parse SKILL.md in %s: %s", folder_path.name, exc)
        return None


def discover_skills_from_path(path: str) -> list[Skill]:
    """
    Discover and load skills from a directory path.
    
    Supports multiple formats:
    1. SKILL.md files (single file per skill)
    2. Skill folders (folder with SKILL.md inside - agentskills.io standard)
    3. Python modules (legacy - with register_skill() function)
    
    Expected structures:
        path/
            skill-name/              # Skill folder (SKILL.md format)
            │   └── SKILL.md
            another-skill.md         # Single SKILL.md file
            legacy_skill.py          # Python module (legacy)
    """
    skills = []
    skills_path = Path(path)
    
    if not skills_path.exists():
        logger.warning("Skills path does not exist: %s", path)
        return skills
    
    # 1. First, look for skill folders (SKILL.md format)
    for item in skills_path.iterdir():
        if item.is_dir():
            skill = load_skill_from_folder(item)
            if skill:
                skills.append(skill)
    
    # 2. Look for standalone SKILL.md files
    for md_file in skills_path.glob("*.md"):
        if md_file.name.upper() == "SKILL.MD":
            try:
                content = md_file.read_text(encoding='utf-8')
                frontmatter, body = parse_skill_md(content)
                
                name = frontmatter.get('name', md_file.stem)
                description = frontmatter.get('description', '')
                instructions = body.strip() if body.strip() else description
                
                skill = Skill(
                    name=name,
                    description=description,
                    instructions=instructions,
                    tools=[],
                )
                skills.append(skill)
                logger.info("Loaded SKILL.md: %s", name)
                
            except Exception as exc:
                logger.error("Failed to parse %s: %s", md_file.name, exc)
    
    # 3. Look for legacy Python modules
    for file_path in skills_path.glob("*.py"):
        if file_path.name.startswith("_"):
            continue
        
        try:
            module_name = file_path.stem
            
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                if hasattr(module, "register_skill"):
                    skill = module.register_skill()
                    if isinstance(skill, Skill):
                        skills.append(skill)
                        logger.info("Loaded legacy skill from: %s", file_path.name)
                        
        except Exception as exc:
            logger.error("Failed to load skill from %s: %s", file_path.name, exc)
    
    return skills


def load_all_skills(max_skills: Optional[int] = None, allowlist: Optional[list[str]] = None) -> SkillRegistry:
    """
    Load all skills from built-in and custom paths.
    
    Sources:
    1. tools/skills/builtins/ - built-in skills
    2. tools/skills/downloaded/ - downloaded skills (auto-loaded if exists)
    3. SKILLS_PATH env var - custom skills directory
    
    Args:
        max_skills: Maximum number of skills to load (None = all)
        allowlist: List of name patterns to filter skills (empty = all allowed)
    """
    import os
    
    registry = SkillRegistry()
    
    # Load built-in skills
    builtin_path = os.path.join(os.path.dirname(__file__), "skills", "builtins")
    if os.path.exists(builtin_path):
        builtin_skills = discover_skills_from_path(builtin_path)
        builtin_skills = _filter_skills(builtin_skills, allowlist)
        for skill in builtin_skills:
            registry.register(skill)
        logger.info("Loaded %d built-in skills", len(builtin_skills))
    
    # Load downloaded skills (if downloaded folder exists)
    # Apply max_skills limit to prevent huge prompts
    if max_skills is None or len(registry._skills) < max_skills:
        downloaded_path = os.path.join(os.path.dirname(__file__), "skills", "downloaded")
        if os.path.exists(downloaded_path):
            remaining = max_skills - len(registry._skills) if max_skills else None
            downloaded_skills = discover_skills_from_path(downloaded_path)
            # Apply allowlist filter
            downloaded_skills = _filter_skills(downloaded_skills, allowlist)
            if remaining is not None and len(downloaded_skills) > remaining:
                logger.info("Limiting to %d of %d downloaded skills", remaining, len(downloaded_skills))
                downloaded_skills = downloaded_skills[:remaining]
            for skill in downloaded_skills:
                registry.register(skill)
            logger.info("Loaded %d downloaded skills", len(downloaded_skills))
    
    # Load custom skills from SKILLS_PATH
    custom_path = os.getenv("SKILLS_PATH", "").strip()
    if custom_path:
        custom_skills = discover_skills_from_path(custom_path)
        custom_skills = _filter_skills(custom_skills, allowlist)
        for skill in custom_skills:
            registry.register(skill)
        logger.info("Loaded %d custom skills from %s", len(custom_skills), custom_path)
    
    return registry


def _filter_skills(skills: list[Skill], allowlist: Optional[list[str]] = None) -> list[Skill]:
    """Filter skills by allowlist patterns."""
    if not allowlist:
        return skills
    
    filtered = []
    for skill in skills:
        # Check if skill name matches any allowlist pattern
        for pattern in allowlist:
            if pattern.lower() in skill.name.lower():
                filtered.append(skill)
                break
    return filtered


# Default skill handlers (for backwards compatibility)

async def default_research_handler(input: str, context: Optional[str] = None, **kwargs) -> dict[str, Any]:
    """Default research handler using web search."""
    from .executors import execute_tool_call
    
    query = f"{input}\n\nContext: {context}" if context else input
    return await execute_tool_call("brave_web_search", {"query": query, "count": 5})


async def default_calculator_handler(input: str, context: Optional[str] = None, **kwargs) -> dict[str, Any]:
    """Default calculator handler."""
    from .executors import execute_tool_call
    
    return await execute_tool_call("calculator", {"expression": input})


async def default_skill_handler(input: str, context: Optional[str] = None, **kwargs) -> dict[str, Any]:
    """
    Default handler for SKILL.md-based skills.
    
    Since SKILL.md skills don't have a Python handler, this returns
    the skill's instructions to be used by the main LLM for execution.
    """
    return {
        "success": True,
        "skill_invoked": True,
        "input": input,
        "context": context,
        "note": "This is a SKILL.md-based skill. Use the skill instructions to process this request.",
    }


# Mapping from skill name patterns to default handlers
_DEFAULT_HANDLERS: dict[str, SkillHandler] = {
    "research": default_research_handler,
    "web-research": default_research_handler,
    "calculator": default_calculator_handler,
}


def get_default_handler(skill_name: str) -> Optional[SkillHandler]:
    """Get default handler for a skill based on name pattern."""
    # Exact match first
    if skill_name in _DEFAULT_HANDLERS:
        return _DEFAULT_HANDLERS[skill_name]
    
    # Pattern match
    for pattern, handler in _DEFAULT_HANDLERS.items():
        if pattern in skill_name or skill_name in pattern:
            return handler
    
    return default_skill_handler


# Popular skill repositories (agentskills.io standard)
DEFAULT_SKILL_REPOS = [
    "vercel-labs/agent-skills",
    "anthropics/skills",
    "sickn33/antigravity-awesome-skills",
    "heilcheng/awesome-agent-skills",
]


def download_skills_from_github(
    repo: str,
    target_dir: str,
    branch: str = "main",
) -> list[str]:
    """
    Download skills from a GitHub repository.
    
    Args:
        repo: GitHub repo in format "owner/repo" or full URL
        target_dir: Directory to extract skills to
        branch: Branch to download (default: main)
    
    Returns:
        List of downloaded skill names
    """
    import shutil
    import subprocess
    
    # Parse repo format
    if "/" in repo and not repo.startswith("http"):
        repo_url = f"https://github.com/{repo}.git"
    else:
        repo_url = repo
    
    # Create temp directory
    import tempfile
    temp_dir = tempfile.mkdtemp(prefix="skills_download_")
    downloaded_skills = []
    
    try:
        # Clone repository
        logger.info("Cloning %s to temp directory...", repo)
        result = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo_url, temp_dir],
            capture_output=True,
            text=True,
            timeout=120,
        )
        
        if result.returncode != 0:
            logger.error("Failed to clone %s: %s", repo, result.stderr)
            return []
        
        # Find SKILL.md files in root and common subfolders
        search_paths = [temp_dir]
        
        # Many repos store skills in a 'skills/' subfolder
        skills_subfolder = os.path.join(temp_dir, 'skills')
        if os.path.exists(skills_subfolder):
            search_paths.append(skills_subfolder)
        
        skills_found = []
        for path in search_paths:
            found = discover_skills_from_path(path)
            skills_found.extend(found)
        
        # Deduplicate by name
        seen = set()
        unique_skills = []
        for skill in skills_found:
            if skill.name not in seen:
                seen.add(skill.name)
                unique_skills.append(skill)
        skills_found = unique_skills
        
        # Create target directory
        os.makedirs(target_dir, exist_ok=True)
        
        # Copy skills - need to find their source location
        for skill in skills_found:
            # Search for the skill folder in all paths
            source_folder = None
            for path in search_paths:
                candidate = os.path.join(path, skill.name)
                if os.path.exists(candidate):
                    source_folder = candidate
                    break
            
            if source_folder:
                dest_folder = os.path.join(target_dir, skill.name)
                if os.path.exists(dest_folder):
                    logger.debug("Skill '%s' already exists, skipping", skill.name)
                    continue
                shutil.copytree(source_folder, dest_folder)
                downloaded_skills.append(skill.name)
                logger.info("Downloaded skill: %s", skill.name)
            else:
                # Single file skill - search in paths
                for path in search_paths:
                    md_files = list(Path(path).glob(f"{skill.name}.md"))
                    for md_file in md_files:
                        dest_file = os.path.join(target_dir, md_file.name)
                        if not os.path.exists(dest_file):
                            shutil.copy2(md_file, dest_file)
                            downloaded_skills.append(md_file.stem)
                            logger.info("Downloaded skill: %s", md_file.stem)
        
        logger.info("Downloaded %d skills from %s", len(downloaded_skills), repo)
        
    except subprocess.TimeoutExpired:
        logger.error("Timeout downloading skills from %s", repo)
    except Exception as exc:
        logger.error("Error downloading skills from %s: %s", repo, exc)
    finally:
        # Cleanup temp directory
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    return downloaded_skills


def download_popular_skills(target_dir: Optional[str] = None) -> dict[str, list[str]]:
    """
    Download popular skills from well-known repositories.
    
    Uses DEFAULT_SKILL_REPOS to fetch skills from:
    - vercel-labs/agent-skills (React, Next.js, web guidelines)
    - anthropics/skills (Official Anthropic skills)
    - sickn33/antigravity-awesome-skills (1,200+ skills)
    - heilcheng/awesome-agent-skills (Curated list)
    
    Args:
        target_dir: Directory to save skills (default: skills/builtins)
    
    Returns:
        Dict mapping repo to list of downloaded skill names
    """
    import os
    
    if target_dir is None:
        target_dir = os.path.join(os.path.dirname(__file__), "skills", "downloaded")
    
    results = {}
    
    # Get repos to download from env or use defaults
    repos_env = os.getenv("SKILLS_DOWNLOAD_REPOS", "").strip()
    repos = repos_env.split(",") if repos_env else DEFAULT_SKILL_REPOS
    
    for repo in repos:
        repo = repo.strip()
        if not repo:
            continue
        
        logger.info("Downloading skills from %s...", repo)
        downloaded = download_skills_from_github(repo, target_dir)
        results[repo] = downloaded
    
    return results