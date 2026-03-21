"""
Tool: calculator
"""

TOOL_CALCULATOR = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a math expression (arithmetic, sqrt, trig, log, pi, e, …).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Expression to evaluate, e.g. 'sqrt(144) + 2**8'.",
                }
            },
            "required": ["expression"],
        },
    },
}


async def execute(expression: str) -> dict:
    """
    Execute calculator tool.
    """
    import math

    _SAFE = {
        "__builtins__": {},
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sqrt": math.sqrt,
        "pow": pow,
        "exp": math.exp,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "floor": math.floor,
        "ceil": math.ceil,
        "pi": math.pi,
        "e": math.e,
    }

    try:
        result = eval(expression, _SAFE, {})
        return {"success": True, "result": result}
    except Exception as exc:
        return {"success": False, "error": str(exc), "expression": expression}
