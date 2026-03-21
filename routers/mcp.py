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
    """Get all available skills from the skill registry."""
    try:
        skill_registry: Any = getattr(request.app.state, 'skill_registry', None)
        if skill_registry is None:
            return []
        return skill_registry.get_tool_schemas()
    except Exception as e:
        logger.error("get_skills error: %s", e)
        return []


def _get_agents(request: Request) -> list[dict[str, Any]]:
    """Get all available agents from the agent registry."""
    try:
        agent_registry: Any = getattr(request.app.state, 'agent_registry', None)
        if agent_registry is None:
            return []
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
        # Get only basic tools (not skills/agents for now)
        tools = _get_tools(request)
        
        # Convert to MCP format
        mcp_tools = []
        for item in tools:
            func = item.get("function", {})
            mcp_tools.append({
                "name": func.get("name", ""),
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