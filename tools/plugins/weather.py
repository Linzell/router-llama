"""
Tool: get_weather
"""

TOOL_GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather data for a location by latitude/longitude. Returns temperature, wind, humidity, and conditions.",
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
                    "description": "Comma-separated weather variables (default: 'current_weather').",
                },
            },
            "required": ["latitude", "longitude"],
        },
    },
}


async def execute(
    latitude: float,
    longitude: float,
    city=None,
    timezone=None,
    variables: str = "current_weather",
) -> dict:
    """
    Execute get_weather tool using Open-Meteo API (free, no API key).
    """
    import httpx

    if city and (latitude is None or longitude is None):
        return {
            "success": False,
            "error": "Must provide latitude and longitude (or use geocoding service).",
        }

    lat = latitude
    lon = longitude
    tz = timezone or "auto"

    if not (-90 <= lat <= 90):
        return {"success": False, "error": f"Latitude must be between -90 and 90, got {lat}"}
    if not (-180 <= lon <= 180):
        return {"success": False, "error": f"Longitude must be between -180 and 180, got {lon}"}

    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": "true",
        "timezone": tz,
    }

    if variables != "current_weather":
        params["current"] = variables
        params["current_weather"] = "true"

    url = "https://api.open-meteo.com/v1/forecast"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        current = data.get("current_weather", {})
        current_weather = {
            "time": current.get("time", ""),
            "temperature": current.get("temperature"),
            "windspeed": current.get("windspeed"),
            "winddirection": current.get("winddirection"),
            "is_day": current.get("is_day"),
            "weathercode": current.get("weathercode"),
        }

        additional = {}
        if "current" in data:
            additional = {
                "temperature_2m": data["current"].get("temperature_2m"),
                "relative_humidity_2m": data["current"].get("relative_humidity_2m"),
                "weather_code": data["current"].get("weather_code"),
                "sunrise": data["current"].get("sunrise"),
                "sunset": data["current"].get("sunset"),
            }

        return {
            "success": True,
            "location": {"latitude": lat, "longitude": lon},
            "timezone": tz,
            "current_weather": current_weather,
            **additional,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc), "latitude": lat, "longitude": lon}
