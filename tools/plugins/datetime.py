"""
Tool: get_current_datetime
"""

TOOL_GET_CURRENT_DATETIME = {
    "type": "function",
    "function": {
        "name": "get_current_datetime",
        "description": "Returns current date, time, and day of week (UTC by default; pass an IANA timezone name to localise).",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone, e.g. 'Europe/Paris'. Default: UTC.",
                    "default": "UTC",
                }
            },
            "required": [],
        },
    },
}


async def execute(timezone: str = "UTC") -> dict:
    """
    Execute get_current_datetime tool.
    """
    from datetime import datetime
    import pytz

    try:
        utc_now = datetime.now(pytz.UTC)
        try:
            tz = pytz.timezone(timezone)
        except pytz.UnknownTimeZoneError:
            return {"success": False, "error": f"Unknown timezone: {timezone!r}"}
        local = utc_now.astimezone(tz)
        return {
            "success": True,
            "timezone": timezone,
            "datetime": local.isoformat(),
            "date": local.strftime("%Y-%m-%d"),
            "time": local.strftime("%H:%M:%S"),
            "day_of_week": local.strftime("%A"),
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}
