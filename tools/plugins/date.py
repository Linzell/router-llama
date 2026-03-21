"""
Tool: calculate_date
"""

TOOL_CALCULATE_DATE = {
    "type": "function",
    "function": {
        "name": "calculate_date",
        "description": "Calculate a date by adding or subtracting days, weeks, months from a start date. Also calculates days between two dates.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "difference"],
                    "description": "Operation: 'add', 'subtract' days, or 'difference' between two dates.",
                },
                "days": {
                    "type": "integer",
                    "description": "Number of days to add/subtract.",
                },
                "start_date": {
                    "type": "string",
                    "description": "Start date in format 'YYYY-MM-DD'. Defaults to today.",
                },
                "end_date": {
                    "type": "string",
                    "description": "End date in format 'YYYY-MM-DD'. Required for 'difference' operation.",
                },
            },
            "required": ["operation"],
        },
    },
}


async def execute(operation: str, days=None, start_date=None, end_date=None) -> dict:
    """
    Execute calculate_date tool.
    """
    from datetime import datetime, timedelta

    try:
        if operation == "difference":
            if not end_date:
                return {"success": False, "error": "end_date is required for difference operation"}
            start = datetime.strptime(start_date or datetime.now().strftime("%Y-%m-%d"), "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
            diff = abs((end - start).days)
            return {
                "success": True,
                "operation": "difference",
                "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d"),
                "days": diff,
            }

        if operation in ["add", "subtract"]:
            if days is None:
                return {"success": False, "error": "days parameter is required for add/subtract"}
            start = datetime.strptime(start_date or datetime.now().strftime("%Y-%m-%d"), "%Y-%m-%d")
            if operation == "add":
                result = start + timedelta(days=days)
            else:
                result = start - timedelta(days=days)
            return {
                "success": True,
                "operation": operation,
                "start_date": start.strftime("%Y-%m-%d"),
                "result_date": result.strftime("%Y-%m-%d"),
                "days_added": days if operation == "add" else -days,
            }

        return {"success": False, "error": f"Invalid operation: {operation}"}

    except ValueError as exc:
        return {"success": False, "error": f"Invalid date format: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
