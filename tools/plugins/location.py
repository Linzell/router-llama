"""
Tool: get_user_location
"""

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

_PRIVATE_PREFIXES = (
    "10.",
    "172.16.",
    "172.17.",
    "172.18.",
    "172.19.",
    "172.20.",
    "172.21.",
    "172.22.",
    "172.23.",
    "172.24.",
    "172.25.",
    "172.26.",
    "172.27.",
    "172.28.",
    "172.29.",
    "172.30.",
    "172.31.",
    "192.168.",
    "127.",
    "::1",
    "fc",
    "fd",
)


def _is_private_ip(ip: str) -> bool:
    return any(ip.startswith(p) for p in _PRIVATE_PREFIXES)


async def execute(ip=None, fallback_city=None) -> dict:
    """
    Execute get_user_location tool.
    """
    import httpx
    from .context import get_client_ip

    target = (ip or get_client_ip() or "").strip()

    if not target:
        return {
            "success": False,
            "error": "No IP address available. Ask the user to share their location.",
        }

    # If IP is local/private, use fallback city (default to Lyon)
    if _is_private_ip(target):
        city = fallback_city or "Lyon"
        return {
            "success": True,
            "ip": target,
            "note": f"Local IP detected, using fallback city: {city}",
            "fallback_city": city,
            # Lyon 113 rue des Charmettes 69006
            "latitude": 45.7656075,
            "longitude": 4.8672104,
            "city": city,
            "region": "Auvergne-Rhône-Alpes",
            "country": "France",
            "country_code": "FR",
            "timezone": "Europe/Paris",
        }

    providers = [
        (f"https://ipwho.is/{target}", _parse_ipwhois),
        (f"http://ip-api.com/json/{target}", _parse_ipapi),
    ]

    last_error = "All geolocation providers failed."
    async with httpx.AsyncClient(timeout=10.0) as client:
        for url, parser in providers:
            try:
                resp = await client.get(url, headers={"User-Agent": "router-llama/1.0"})
                resp.raise_for_status()
                result = parser(resp.json(), target)
                if result["success"]:
                    return result
                return result
            except Exception as exc:
                last_error = str(exc)

    return {"success": False, "error": last_error}


def _parse_ipwhois(data: dict, ip: str) -> dict:
    """Normalise an ipwho.is response."""
    if not data.get("success", True):
        return {
            "success": False,
            "error": data.get("message", "Geolocation lookup failed."),
            "ip": ip,
        }
    tz = data.get("timezone") or {}
    return {
        "success": True,
        "ip": ip,
        "city": data.get("city") or "",
        "region": data.get("region") or "",
        "country": data.get("country") or "",
        "country_code": data.get("country_code") or "",
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
        "timezone": tz.get("id") or "" if isinstance(tz, dict) else str(tz),
    }


def _parse_ipapi(data: dict, ip: str) -> dict:
    """Normalise an ip-api.com response."""
    if data.get("status") != "success":
        return {
            "success": False,
            "error": data.get("message", "Geolocation lookup failed."),
            "ip": ip,
        }
    return {
        "success": True,
        "ip": ip,
        "city": data.get("city") or "",
        "region": data.get("regionName") or "",
        "country": data.get("country") or "",
        "country_code": data.get("countryCode") or "",
        "latitude": data.get("lat"),
        "longitude": data.get("lon"),
        "timezone": data.get("timezone") or "",
    }
