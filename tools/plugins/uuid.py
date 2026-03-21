"""
Tool: generate_uuid
"""

TOOL_GENERATE_UUID = {
    "type": "function",
    "function": {
        "name": "generate_uuid",
        "description": "Generate a random UUID v4.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}


async def execute() -> dict:
    """
    Execute generate_uuid tool.
    """
    import uuid

    try:
        return {"success": True, "uuid": str(uuid.uuid4())}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
