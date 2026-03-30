"""
router-llama / routers / mcp.py

MCP (Model Context Protocol) server for OpenCode integration.
Exposes skills and tools as MCP tools for external agents like OpenCode.

MCP Protocol: https://modelcontextprotocol.io
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("mcp")

router = APIRouter(prefix="/mcp", tags=["mcp"])


def _get_tools(request: Request) -> list[dict[str, Any]]:
    """Get all available tools from the tool registry."""
    try:
        tool_registry: Any = getattr(request.app.state, 'tool_registry', None)
        if tool_registry is None:
            return []
        return tool_registry.get_enabled_tools_schema()
    except Exception as e:
        logger.error("get_tools error: %s", e)
        return []


def _get_skills(request: Request) -> list[dict[str, Any]]:
    """Get all available skills from the skill registry (lazy loaded)."""
    try:
        skill_registry: Any = getattr(request.app.state, 'skill_registry', None)
        if skill_registry is None:
            # Lazy load skills on first MCP request only
            from tools.skills import load_all_skills
            # Use settings to limit skills loaded (prevents huge prompts)
            max_skills = getattr(request.app.state.settings, 'MAX_SKILLS_LOADED', 30)
            allowlist_str = getattr(request.app.state.settings, 'SKILLS_ALLOWLIST', "")
            allowlist = [p.strip() for p in allowlist_str.split(",") if p.strip()]
            skill_registry = load_all_skills(max_skills=max_skills, allowlist=allowlist if allowlist else None)
            request.app.state.skill_registry = skill_registry
            logger.info("Lazy loaded %d skills (max: %d, allowlist: %d patterns)", len(skill_registry.get_all()), max_skills, len(allowlist))
        # Return schemas with same limit
        max_skills = getattr(request.app.state.settings, 'MAX_SKILLS_LOADED', 30)
        return skill_registry.get_tool_schemas(limit=max_skills)
    except Exception as e:
        logger.error("get_skills error: %s", e)
        return []


def _get_agents(request: Request) -> list[dict[str, Any]]:
    """Get all available agents from the agent registry (lazy loaded)."""
    try:
        agent_registry: Any = getattr(request.app.state, 'agent_registry', None)
        if agent_registry is None:
            # Lazy load agents
            from tools.agents import create_default_agents
            agent_registry = create_default_agents()
            request.app.state.agent_registry = agent_registry
        return agent_registry.get_tool_schemas()
    except Exception as e:
        logger.error("get_agents error: %s", e)
        return []


@router.post("")
async def mcp_handler(request: Request) -> JSONResponse:
    """
    MCP JSON-RPC handler.
    
    Supports:
    - initialize: Get server capabilities
    - tools/list: List available tools
    - tools/call: Execute a tool
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}
        )
    
    jsonrpc = body.get("jsonrpc", "2.0")
    method = body.get("method")
    params = body.get("params", {})
    msg_id = body.get("id")
    
    # Handle each method
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "serverInfo": {
                "name": "router-llama",
                "version": "1.0.0",
            },
            "capabilities": {
                "tools": {},
            },
        }
        return JSONResponse(content={
            "jsonrpc": jsonrpc,
            "id": msg_id,
            "result": result
        })
    
    elif method == "tools/list":
        # Get tools, skills, and agents (all lazy loaded)
        tools = _get_tools(request)
        skills = _get_skills(request)
        agents = _get_agents(request)
        
        # Combine all
        all_items = tools + skills + agents
        
        # Convert to MCP format
        mcp_tools = []
        seen_names = set()
        for item in all_items:
            func = item.get("function", {})
            name = func.get("name", "")
            # Skip duplicates (skills/agents may have same name as tools)
            if name and name not in seen_names:
                seen_names.add(name)
                mcp_tools.append({
                    "name": name,
                    "description": func.get("description", ""),
                    "inputSchema": func.get("parameters", {}),
                })
        
        return JSONResponse(content={
            "jsonrpc": jsonrpc,
            "id": msg_id,
            "result": {"tools": mcp_tools}
        })
    
    elif method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments", {})
        
        if not tool_name:
            return JSONResponse(content={
                "jsonrpc": jsonrpc,
                "id": msg_id,
                "error": {"code": -32600, "message": "Invalid params: missing name"}
            })
        
        # Execute the tool
        try:
            from tools.executors import execute_tool_call
            result = await execute_tool_call(tool_name, tool_args)
            
            return JSONResponse(content={
                "jsonrpc": jsonrpc,
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": str(result)
                        }
                    ]
                }
            })
        except Exception as exc:
            logger.error("MCP tool execution failed: %s", exc)
            return JSONResponse(content={
                "jsonrpc": jsonrpc,
                "id": msg_id,
                "error": {"code": -32603, "message": f"Internal error: {str(exc)}"}
            })
    
    # Unknown method
    return JSONResponse(content={
        "jsonrpc": jsonrpc,
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"}
    })


@router.get("/health")
async def mcp_health() -> dict[str, Any]:
    """Health check for MCP server."""
    return {
        "status": "ok",
        "server": "router-llama-mcp",
        "version": "1.0.0",
    }