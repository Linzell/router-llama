# OpenCode Agents

This directory contains OpenCode agent definitions in the standard Markdown format.

## Usage

Copy these agent files to your local OpenCode agents directory:

```bash
# For all users (global)
cp *.md ~/.config/opencode/agents/

# For current project only
cp *.md .opencode/agents/
```

## Available Agents

### code-review.md
- **Mode**: subagent
- **Purpose**: Code review without making changes
- **Permissions**: edit=deny, bash=deny

### plan.md
- **Mode**: primary  
- **Purpose**: Planning and analysis (read-only)
- **Permissions**: edit=deny, bash=deny

### security-auditor.md
- **Mode**: subagent
- **Purpose**: Security vulnerability analysis
- **Permissions**: edit=deny, bash=deny, webfetch=deny

## JSON Configuration

Alternatively, you can use `opencode.json` in the project root:

```json
{
  "agent": {
    "code-review": {
      "description": "Reviews code for quality and best practices",
      "mode": "subagent",
      "temperature": 0.1,
      "permission": {
        "edit": "deny",
        "bash": "deny"
      }
    }
  }
}
```

See https://opencode.ai/docs/agents for full documentation.