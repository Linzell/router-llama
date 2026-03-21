"""
router-llama / tools/definitions.py

Tool definitions in OpenAI function calling format.
Each tool: name + 1-sentence description + minimal parameter schema.
"""

from typing import Any

# ── Date / Time ───────────────────────────────────────────────────────────────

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

# ── Web Search ────────────────────────────────────────────────────────────────

TOOL_BRAVE_WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "brave_web_search",
        "description": "Search the web for current or factual information not in training data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query.",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of results (1-20).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                },
            },
            "required": ["query"],
        },
    },
}

TOOL_BRAVE_NEWS_SEARCH = {
    "type": "function",
    "function": {
        "name": "brave_news_search",
        "description": "Search recent news articles (pd=past day, pw=past week, pm=past month).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "News query.",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of results (1-20).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                },
                "freshness": {
                    "type": "string",
                    "enum": ["pd", "pw", "pm"],
                    "description": "Recency filter: pd=past day, pw=past week, pm=past month.",
                    "default": "pd",
                },
            },
            "required": ["query"],
        },
    },
}

# ── Calculator ────────────────────────────────────────────────────────────────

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

# ── Geolocation ───────────────────────────────────────────────────────────────

TOOL_GET_USER_LOCATION = {
    "type": "function",
    "function": {
        "name": "get_user_location",
        "description": "Returns the user's approximate location (city, region, country, coordinates, timezone) from their IP address. Call this BEFORE any 'near me', local search, or weather query.",
        "parameters": {
            "type": "object",
            "properties": {
                "ip": {
                    "type": "string",
                    "description": "IP address to look up. Omit to use the current user's IP.",
                },
                "fallback_city": {
                    "type": "string",
                    "description": "Fallback city to use if IP is local/private (e.g., 'Lyon', 'Paris').",
                }
            },
            "required": [],
        },
    },
}

# ── Utilities ─────────────────────────────────────────────────────────────────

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

# ── Weather ───────────────────────────────────────────────────────────────────

TOOL_GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather data for a location by latitude/longitude (or city name). Returns temperature, wind, humidity, and conditions.",
        "parameters": {
            "type": "object",
            "properties": {
                "latitude": {
                    "type": "number",
                    "description": "Latitude (-90 to 90).",
                },
                "longitude": {
                    "type": "number",
                    "description": "Longitude (-180 to 180).",
                },
                "city": {
                    "type": "string",
                    "description": "City name (alternative to lat/lon).",
                },
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone, e.g. 'Europe/London'. Default: system timezone.",
                },
                "variables": {
                    "type": "string",
                    "description": "Comma-separated weather variables (default: 'current_weather'). Examples: temperature_2m,wind_speed_10m,relative_humidity_2m,weather_code,precipitation.",
                },
            },
            "required": ["latitude", "longitude"],
        },
    },
}

# ── Currency Conversion ────────────────────────────────────────────────────────

TOOL_CONVERT_CURRENCY = {
    "type": "function",
    "function": {
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another using current exchange rates.",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                    "description": "Amount to convert.",
                },
                "from_currency": {
                    "type": "string",
                    "description": "Source currency code (e.g., 'USD', 'EUR', 'GBP').",
                },
                "to_currency": {
                    "type": "string",
                    "description": "Target currency code (e.g., 'USD', 'EUR', 'GBP').",
                },
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
}

# ── Unit Conversion ───────────────────────────────────────────────────────────

TOOL_CONVERT_UNITS = {
    "type": "function",
    "function": {
        "name": "convert_units",
        "description": "Convert between different units of measurement (length, weight, temperature, volume, area, speed, time).",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The numeric value to convert.",
                },
                "from_unit": {
                    "type": "string",
                    "description": "Source unit (e.g., 'km', 'lb', 'celsius', 'gallon').",
                },
                "to_unit": {
                    "type": "string",
                    "description": "Target unit (e.g., 'miles', 'kg', 'fahrenheit', 'liter').",
                },
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}

# ── Time Zone Conversion ─────────────────────────────────────────────────────

TOOL_CONVERT_TIMEZONE = {
    "type": "function",
    "function": {
        "name": "convert_timezone",
        "description": "Convert a time from one timezone to another. Returns the converted time in both source and target timezones.",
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

# ── Date Calculator ───────────────────────────────────────────────────────────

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
                    "description": "Number of days to add/subtract (required for add/subtract operations).",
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

# ── Week Number ───────────────────────────────────────────────────────────────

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

# ── Registry ──────────────────────────────────────────────────────────────────

AVAILABLE_TOOLS: dict[str, dict[str, Any]] = {
    "get_current_datetime": TOOL_GET_CURRENT_DATETIME,
    "get_user_location": TOOL_GET_USER_LOCATION,
    "brave_web_search": TOOL_BRAVE_WEB_SEARCH,
    "brave_news_search": TOOL_BRAVE_NEWS_SEARCH,
    "calculator": TOOL_CALCULATOR,
    "generate_uuid": TOOL_GENERATE_UUID,
    "get_weather": TOOL_GET_WEATHER,
    "convert_currency": TOOL_CONVERT_CURRENCY,
    "convert_units": TOOL_CONVERT_UNITS,
    "convert_timezone": TOOL_CONVERT_TIMEZONE,
    "calculate_date": TOOL_CALCULATE_DATE,
    "get_week_number": TOOL_GET_WEEK_NUMBER,
}


def get_tool_schema(tool_name: str) -> dict[str, Any]:
    """Return the schema for *tool_name*, or raise KeyError."""
    if tool_name not in AVAILABLE_TOOLS:
        raise KeyError(
            f"Tool '{tool_name}' not found. Available: {', '.join(AVAILABLE_TOOLS)}"
        )
    return AVAILABLE_TOOLS[tool_name]


def get_all_tools_schema() -> list[dict[str, Any]]:
    """All tool schemas as a list (for injection into LLM requests)."""
    return list(AVAILABLE_TOOLS.values())


def get_tool_names() -> list[str]:
    """Sorted list of available tool names."""
    return sorted(AVAILABLE_TOOLS)
