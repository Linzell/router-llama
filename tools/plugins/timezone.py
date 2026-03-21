"""
Tool: convert_timezone
"""

TOOL_CONVERT_TIMEZONE = {
    "type": "function",
    "function": {
        "name": "convert_timezone",
        "description": "Convert a time from one timezone to another.",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {
                    "type": "string",
                    "description": "Time to convert in format 'HH:MM' or 'YYYY-MM-DD HH:MM'.",
                },
                "from_timezone": {
                    "type": "string",
                    "description": "Source IANA timezone (e.g., 'Europe/Paris', 'America/New_York').",
                },
                "to_timezone": {
                    "type": "string",
                    "description": "Target IANA timezone (e.g., 'Europe/Paris', 'America/New_York').",
                },
            },
            "required": ["time", "from_timezone", "to_timezone"],
        },
    },
}


async def execute(time: str, from_timezone: str, to_timezone: str) -> dict:
    """
    Execute convert_timezone tool.
    """
    from datetime import datetime
    import pytz

    try:
        from_tz = pytz.timezone(from_timezone)
        to_tz = pytz.timezone(to_timezone)
    except pytz.UnknownTimeZoneError as exc:
        return {"success": False, "error": f"Unknown timezone: {exc}"}

    try:
        if len(time.split()) == 1:
            today = datetime.now(pytz.UTC).date()
            naive_dt = datetime.strptime(time, "%H:%M")
            dt = datetime.combine(today, naive_dt.time())
            dt = from_tz.localize(dt)
        else:
            dt = datetime.strptime(time, "%Y-%m-%d %H:%M")
            dt = from_tz.localize(dt)

        target_dt = dt.astimezone(to_tz)

        return {
            "success": True,
            "from": {"time": dt.strftime("%Y-%m-%d %H:%M"), "timezone": from_timezone},
            "to": {"time": target_dt.strftime("%Y-%m-%d %H:%M"), "timezone": to_timezone},
        }
    except ValueError:
        return {"success": False, "error": "Invalid time format. Use 'HH:MM' or 'YYYY-MM-DD HH:MM'"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
