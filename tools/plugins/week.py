"""
Tool: get_week_number
"""

TOOL_GET_WEEK_NUMBER = {
    "type": "function",
    "function": {
        "name": "get_week_number",
        "description": "Get the ISO week number for a given date. ISO weeks start on Monday.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Date in format 'YYYY-MM-DD'. Defaults to today.",
                },
            },
            "required": [],
        },
    },
}


async def execute(date=None) -> dict:
    """
    Execute get_week_number tool.
    """
    from datetime import datetime
    import pytz

    try:
        if date:
            dt = datetime.strptime(date, "%Y-%m-%d")
        else:
            dt = datetime.now(pytz.UTC)
        iso_calendar = dt.isocalendar()
        return {
            "success": True,
            "date": dt.strftime("%Y-%m-%d"),
            "week_number": iso_calendar[1],
            "weekday": iso_calendar[2],
            "year": iso_calendar[0],
        }
    except ValueError as exc:
        return {"success": False, "error": f"Invalid date format: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
