"""
router-llama / tools/executors.py

Tool executor functions — one async function per tool.
Each executor accepts only the args declared in definitions.py,
returns a plain dict, and never raises (errors → {"success": false}).
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import uuid as _uuid
from datetime import datetime, timedelta
from typing import Any, Optional

import httpx
import json
import pytz

logger = logging.getLogger(__name__)


# ── Shared httpx client ───────────────────────────────────────────────────────
# Lazily created on first use to avoid event-loop issues at import time.
# Uses connection pooling, so all tool executors share the same TCP connections.

_http_client: httpx.AsyncClient | None = None


def _get_http_client(timeout: float = 30.0) -> httpx.AsyncClient:
    """Return (and lazily create) a module-level shared httpx.AsyncClient."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
            ),
            follow_redirects=True,
        )
    return _http_client


async def close_http_client() -> None:
    """Gracefully close the shared client (call on app shutdown)."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None


# ── Date / Time ───────────────────────────────────────────────────────────────


async def get_current_datetime(timezone: str = "UTC") -> dict[str, Any]:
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
        logger.error("get_current_datetime: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Web Search ────────────────────────────────────────────────────────────────


async def brave_web_search(query: str, count: int = 5) -> dict[str, Any]:
    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "error": "BRAVE_API_KEY not set.", "query": query}
    try:
        client = _get_http_client()
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"Accept": "application/json", "X-Subscription-Token": api_key},
            params={"q": query, "count": min(count, 20)},
        )
        resp.raise_for_status()
        data = resp.json()
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "description": r.get("description", ""),
            }
            for r in data.get("web", {}).get("results", [])[:count]
        ]
        return {"success": True, "query": query, "results": results}
    except httpx.HTTPError as exc:
        logger.error("brave_web_search HTTP: %s", exc)
        return {"success": False, "error": str(exc), "query": query}
    except Exception as exc:
        logger.error("brave_web_search: %s", exc)
        return {"success": False, "error": str(exc), "query": query}


async def brave_news_search(
    query: str, count: int = 5, freshness: str = "pd"
) -> dict[str, Any]:
    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "error": "BRAVE_API_KEY not set.", "query": query}
    try:
        client = _get_http_client()
        resp = await client.get(
            "https://api.search.brave.com/res/v1/news/search",
            headers={"Accept": "application/json", "X-Subscription-Token": api_key},
            params={"q": query, "count": min(count, 20), "freshness": freshness},
        )
        resp.raise_for_status()
        data = resp.json()
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "description": r.get("description", ""),
                "age": r.get("age", ""),
                "source": r.get("meta_url", {}).get("hostname", ""),
            }
            for r in data.get("results", [])[:count]
        ]
        return {
            "success": True,
            "query": query,
            "freshness": freshness,
            "results": results,
        }
    except httpx.HTTPError as exc:
        logger.error("brave_news_search HTTP: %s", exc)
        return {"success": False, "error": str(exc), "query": query}
    except Exception as exc:
        logger.error("brave_news_search: %s", exc)
        return {"success": False, "error": str(exc), "query": query}


# ── Calculator ────────────────────────────────────────────────────────────────


async def calculator(expression: str) -> dict[str, Any]:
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
        logger.error("calculator: %s", exc)
        return {"success": False, "error": str(exc), "expression": expression}


# ── Geolocation ───────────────────────────────────────────────────────────────
#
# Providers (both free, no account, no API key ever):
#   1. ipwho.is    — primary,  HTTPS, no registration
#   2. ip-api.com  — fallback, HTTP only free tier, running since 2012,
#                    "We will never require an API key or registration"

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


def _parse_ipwhois(data: dict[str, Any], ip: str) -> dict[str, Any]:
    """Normalise an ipwho.is response into the standard result shape."""
    # ipwho.is signals failure with {"success": false, "message": "..."}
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


def _parse_ipapi(data: dict[str, Any], ip: str) -> dict[str, Any]:
    """Normalise an ip-api.com response into the standard result shape."""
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


async def get_user_location(
    ip: Optional[str] = None, fallback_city: Optional[str] = None
) -> dict[str, Any]:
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
        # (url, parser, label)
        (f"https://ipwho.is/{target}", _parse_ipwhois, "ipwho.is"),
        (f"http://ip-api.com/json/{target}", _parse_ipapi, "ip-api.com"),
    ]

    last_error = "All geolocation providers failed."
    client = _get_http_client()
    for url, parser, label in providers:
        try:
            resp = await client.get(url, headers={"User-Agent": "router-llama/1.0"})
            resp.raise_for_status()
            result = parser(resp.json(), target)
            if result["success"]:
                logger.debug("get_user_location: %s ok for %s", label, target)
                return result
            # Provider returned a logical error (bad IP, etc.) — no point
            # trying the fallback for the same bad input.
            return result
        except httpx.HTTPStatusError as exc:
            last_error = f"{label} HTTP {exc.response.status_code}"
            logger.warning(
                "get_user_location: %s — trying next provider", last_error
            )
        except httpx.ConnectError:
            last_error = f"{label} unreachable"
            logger.warning(
                "get_user_location: %s — trying next provider", last_error
            )
        except Exception as exc:
            last_error = f"{label}: {exc}"
            logger.warning(
                "get_user_location: %s — trying next provider", last_error
            )

    logger.error("get_user_location: all providers failed for %s", target)
    return {"success": False, "error": last_error}


# ── Utilities ─────────────────────────────────────────────────────────────────


async def generate_uuid() -> dict[str, Any]:
    try:
        return {"success": True, "uuid": str(_uuid.uuid4())}
    except Exception as exc:
        logger.error("generate_uuid: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Weather ───────────────────────────────────────────────────────────────────

async def get_weather(
    latitude: float,
    longitude: float,
    city: Optional[str] = None,
    timezone: Optional[str] = None,
    variables: str = "current_weather",
) -> dict[str, Any]:
    """
    Get weather data from Open-Meteo (free, no API key required).
    See: https://open-meteo.com/docs
    """
    if city and (latitude is None or longitude is None):
        return {
            "success": False,
            "error": "Must provide latitude and longitude (or use geocoding service).",
        }

    lat = latitude
    lon = longitude
    tz = timezone or "auto"

    # Validate coordinates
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
        client = _get_http_client()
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

        # Additional data if requested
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
    except httpx.HTTPError as exc:
        logger.error("get_weather HTTP: %s", exc)
        return {"success": False, "error": str(exc), "latitude": lat, "longitude": lon}
    except Exception as exc:
        logger.error("get_weather: %s", exc)
        return {"success": False, "error": str(exc), "latitude": lat, "longitude": lon}


# ── Currency Conversion ────────────────────────────────────────────────────────

async def convert_currency(
    amount: float, from_currency: str, to_currency: str
) -> dict[str, Any]:
    """
    Convert currency using exchangerate-api.com (free, no API key required).
    """
    url = f"https://open.er-api.com/v6/latest/{from_currency.upper()}"
    try:
        client = _get_http_client()
        resp = await client.get(url)
        resp.raise_for_status()
        data = resp.json()
        rates = data.get("rates", {})
        if to_currency.upper() not in rates:
            return {
                "success": False,
                "error": f"Currency {to_currency} not found in exchange rates",
            }
        rate = rates[to_currency.upper()]
        result = amount * rate
        return {
            "success": True,
            "from": {"amount": amount, "currency": from_currency.upper()},
            "to": {"amount": round(result, 2), "currency": to_currency.upper()},
            "rate": rate,
            "timestamp": data.get("time_last_update_utc", ""),
        }
    except httpx.HTTPError as exc:
        logger.error("convert_currency HTTP: %s", exc)
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        logger.error("convert_currency: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Unit Conversion ───────────────────────────────────────────────────────────

async def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """
    Convert between units of measurement.
    Supported: length, weight, temperature, volume, area, speed, time.
    """
    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    # Length conversions (to meters)
    length_to_meters = {
        "meter": 1, "meters": 1, "m": 1,
        "kilometer": 1000, "kilometers": 1000, "km": 1000,
        "centimeter": 0.01, "centimeters": 0.01, "cm": 0.01,
        "millimeter": 0.001, "millimeters": 0.001, "mm": 0.001,
        "mile": 1609.344, "miles": 1609.344, "mi": 1609.344,
        "yard": 0.9144, "yards": 0.9144, "yd": 0.9144,
        "foot": 0.3048, "feet": 0.3048, "ft": 0.3048,
        "inch": 0.0254, "inches": 0.0254, "in": 0.0254,
        "nautical mile": 1852, "nautical miles": 1852, "nm": 1852,
    }

    # Weight conversions (to kilograms)
    weight_to_kg = {
        "kilogram": 1, "kilograms": 1, "kg": 1,
        "gram": 0.001, "grams": 0.001, "g": 0.001,
        "milligram": 0.000001, "milligrams": 0.000001, "mg": 0.000001,
        "pound": 0.453592, "pounds": 0.453592, "lb": 0.453592, "lbs": 0.453592,
        "ounce": 0.0283495, "ounces": 0.0283495, "oz": 0.0283495,
        "ton": 1000, "tons": 1000, "metric ton": 1000, "metric tons": 1000,
    }

    # Volume conversions (to liters)
    volume_to_liters = {
        "liter": 1, "liters": 1, "l": 1,
        "milliliter": 0.001, "milliliters": 0.001, "ml": 0.001,
        "gallon": 3.78541, "gallons": 3.78541, "gal": 3.78541,
        "quart": 0.946353, "quarts": 0.946353,
        "pint": 0.473176, "pints": 0.473176, "pt": 0.473176,
        "cup": 0.236588, "cups": 0.236588,
        "fluid ounce": 0.0295735, "fluid ounces": 0.0295735, "fl oz": 0.0295735,
    }

    # Temperature conversions
    def celsius_to_fahrenheit(c: float) -> float:
        return (c * 9/5) + 32

    def fahrenheit_to_celsius(f: float) -> float:
        return (f - 32) * 5/9

    def celsius_to_kelvin(c: float) -> float:
        return c + 273.15

    def kelvin_to_celsius(k: float) -> float:
        return k - 273.15

    # Area conversions (to square meters)
    area_to_sqm = {
        "square meter": 1, "square meters": 1, "sqm": 1, "m2": 1,
        "square kilometer": 1000000, "square kilometers": 1000000, "sqkm": 1e6, "km2": 1e6,
        "square centimeter": 0.0001, "square centimeters": 0.0001, "sqcm": 0.0001, "cm2": 0.0001,
        "hectare": 10000, "hectares": 10000, "ha": 10000,
        "acre": 4046.86, "acres": 4046.86,
        "square foot": 0.092903, "square feet": 0.092903, "sqft": 0.092903, "ft2": 0.092903,
        "square inch": 0.00064516, "square inches": 0.00064516, "sqin": 0.00064516, "in2": 0.00064516,
        "square mile": 2589988.11, "square miles": 2589988.11, "sqmi": 2589988.11, "mi2": 2589988.11,
    }

    # Speed conversions (to m/s)
    speed_to_ms = {
        "m/s": 1, "meter per second": 1,
        "km/h": 0.277778, "kilometer per hour": 0.277778, "kmh": 0.277778,
        "mph": 0.44704, "mile per hour": 0.44704,
        "knot": 0.514444, "knots": 0.514444,
        "ft/s": 0.3048, "foot per second": 0.3048,
    }

    try:
        # Check for temperature special cases
        temp_units = ["celsius", "fahrenheit", "kelvin", "c", "f", "k"]
        if from_unit in temp_units and to_unit in temp_units:
            # Convert to celsius first
            if from_unit in ["celsius", "c"]:
                c = value
            elif from_unit in ["fahrenheit", "f"]:
                c = fahrenheit_to_celsius(value)
            else:  # kelvin
                c = kelvin_to_celsius(value)

            # Convert from celsius to target
            if to_unit in ["celsius", "c"]:
                result = c
            elif to_unit in ["fahrenheit", "f"]:
                result = celsius_to_fahrenheit(c)
            else:  # kelvin
                result = celsius_to_kelvin(c)

            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 4), "unit": to_unit},
                "category": "temperature",
            }

        # Try length conversion
        if from_unit in length_to_meters and to_unit in length_to_meters:
            meters = value * length_to_meters[from_unit]
            result = meters / length_to_meters[to_unit]
            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 6), "unit": to_unit},
                "category": "length",
            }

        # Try weight conversion
        if from_unit in weight_to_kg and to_unit in weight_to_kg:
            kg = value * weight_to_kg[from_unit]
            result = kg / weight_to_kg[to_unit]
            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 6), "unit": to_unit},
                "category": "weight",
            }

        # Try volume conversion
        if from_unit in volume_to_liters and to_unit in volume_to_liters:
            liters = value * volume_to_liters[from_unit]
            result = liters / volume_to_liters[to_unit]
            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 6), "unit": to_unit},
                "category": "volume",
            }

        # Try area conversion
        if from_unit in area_to_sqm and to_unit in area_to_sqm:
            sqm = value * area_to_sqm[from_unit]
            result = sqm / area_to_sqm[to_unit]
            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 6), "unit": to_unit},
                "category": "area",
            }

        # Try speed conversion
        if from_unit in speed_to_ms and to_unit in speed_to_ms:
            ms = value * speed_to_ms[from_unit]
            result = ms / speed_to_ms[to_unit]
            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 6), "unit": to_unit},
                "category": "speed",
            }

        return {
            "success": False,
            "error": f"Unsupported conversion: {from_unit} to {to_unit}",
        }

    except Exception as exc:
        logger.error("convert_units: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Time Zone Conversion ─────────────────────────────────────────────────────

async def convert_timezone(
    time: str, from_timezone: str, to_timezone: str
) -> dict[str, Any]:
    """
    Convert time from one timezone to another.
    """
    try:
        from_tz = pytz.timezone(from_timezone)
        to_tz = pytz.timezone(to_timezone)
    except pytz.UnknownTimeZoneError as exc:
        return {"success": False, "error": f"Unknown timezone: {exc}"}

    try:
        # Parse time string
        if len(time.split()) == 1:  # Only time provided
            today = datetime.now(pytz.UTC).date()
            naive_dt = datetime.strptime(time, "%H:%M")
            dt = datetime.combine(today, naive_dt.time())
            dt = from_tz.localize(dt)
        else:  # Date and time provided
            dt = datetime.strptime(time, "%Y-%m-%d %H:%M")
            dt = from_tz.localize(dt)

        # Convert to target timezone
        target_dt = dt.astimezone(to_tz)

        return {
            "success": True,
            "from": {
                "time": dt.strftime("%Y-%m-%d %H:%M"),
                "timezone": from_timezone,
            },
            "to": {
                "time": target_dt.strftime("%Y-%m-%d %H:%M"),
                "timezone": to_timezone,
            },
        }
    except ValueError:
        return {"success": False, "error": "Invalid time format. Use 'HH:MM' or 'YYYY-MM-DD HH:MM'"}
    except Exception as exc:
        logger.error("convert_timezone: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Date Calculator ──────────────────────────────────────────────────────────

async def calculate_date(
    operation: str,
    days: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict[str, Any]:
    """
    Calculate dates: add days, subtract days, or get difference between dates.
    """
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
            start = datetime.strptime(
                start_date or datetime.now().strftime("%Y-%m-%d"), "%Y-%m-%d"
            )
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
        logger.error("calculate_date: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Week Number ──────────────────────────────────────────────────────────────

async def get_week_number(date: Optional[str] = None) -> dict[str, Any]:
    """
    Get ISO week number for a date.
    """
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
        logger.error("get_week_number: %s", exc)
        return {"success": False, "error": str(exc)}


# ── Dispatcher ────────────────────────────────────────────────────────────────


_EXECUTORS: dict[str, Any] = {
    "get_current_datetime": get_current_datetime,
    "get_user_location": get_user_location,
    "brave_web_search": brave_web_search,
    "brave_news_search": brave_news_search,
    "calculator": calculator,
    "generate_uuid": generate_uuid,
    "get_weather": get_weather,
    "convert_currency": convert_currency,
    "convert_units": convert_units,
    "convert_timezone": convert_timezone,
    "calculate_date": calculate_date,
    "get_week_number": get_week_number,
}

# Skill execution (SKILL.md format)
_skill_registry = None


def configure_skill_execution(registry) -> None:
    """Configure skill execution with registry."""
    global _skill_registry
    _skill_registry = registry
    logger.info("Skill execution configured with %d skills", len(registry.get_all()))


async def execute_skill(skill_name: str, input: str, context: str = None) -> dict[str, Any]:
    """Execute a skill by name."""
    if _skill_registry is None:
        return {"success": False, "error": "Skill execution not configured."}
    
    skill = _skill_registry.get(skill_name)
    if skill is None:
        return {"success": False, "error": f"Unknown skill: {skill_name}"}
    
    try:
        result = await skill.execute(input=input, context=context)
        return result
    except Exception as exc:
        logger.error("execute_skill %s: %s", skill_name, exc)
        return {"success": False, "error": str(exc), "skill": skill_name}


# ── Agent execution (sub-agent dispatch) ─────────────────────────────────────

_agent_registry = None
_agent_llm_pool = None
_agent_tool_registry = None
_agent_routing_memory = None  # AgentRoutingMemory instance (Phase 2b)
_MAX_AGENT_TOOL_ITERATIONS = 5  # cap sub-agent tool-call loops


def configure_agent_execution(registry, llm_pool, tool_registry=None, routing_memory=None) -> None:
    """Configure agent execution with registry, LLM pool, and tool registry.

    Must be called at startup so ``execute_agent()`` can spawn sub-LLM calls.

    Args:
        registry: AgentRegistry instance with loaded agents.
        llm_pool: List of LLMRouter instances (same as app.state.llm_pool).
        tool_registry: Optional ToolRegistry for scoping sub-agent tools.
        routing_memory: Optional AgentRoutingMemory for storing dispatch outcomes.
    """
    global _agent_registry, _agent_llm_pool, _agent_tool_registry, _agent_routing_memory
    _agent_registry = registry
    _agent_llm_pool = llm_pool
    _agent_tool_registry = tool_registry
    _agent_routing_memory = routing_memory
    agent_names = [a.name for a in registry.get_all()]
    logger.info(
        "Agent execution configured with %d agents: %s (routing_memory=%s)",
        len(agent_names),
        ", ".join(agent_names),
        "enabled" if routing_memory else "disabled",
    )


def _build_agent_tool_schemas(agent) -> list[dict[str, Any]]:
    """Return OpenAI-format tool schemas scoped to *agent*.allowed_tools.

    Rules:
    - ``allowed_tools == []``  → no tools (analysis-only agent)
    - ``allowed_tools == ['*']`` → all enabled tools from the tool registry
    - otherwise → only the listed tool names

    Falls back to an empty list when the tool registry is not configured.
    """
    if not agent.allowed_tools or _agent_tool_registry is None:
        return []

    if agent.allowed_tools == ["*"]:
        return _agent_tool_registry.get_enabled_tools_schema()

    # Filter: only schemas whose function.name is in the allow-list
    all_schemas = _agent_tool_registry.get_enabled_tools_schema()
    allowed = set(agent.allowed_tools)
    return [s for s in all_schemas if s.get("function", {}).get("name") in allowed]


async def execute_agent(agent_name: str, task: str, context: str = None) -> dict[str, Any]:
    """Execute a sub-agent by name.

    Spawns a fresh, stateless LLM call using the agent's system prompt
    (instructions from the markdown file) and the caller-provided task.
    The sub-agent gets no conversation history — only the task + optional
    context.  This keeps sub-agent calls isolated and prevents context bloat.

    When the agent has ``allowed_tools``, the corresponding tool schemas are
    injected into the sub-LLM call via the ``extra`` parameter.  If the
    sub-agent responds with ``tool_calls``, this function executes them and
    loops back (up to ``_MAX_AGENT_TOOL_ITERATIONS`` times) until the agent
    produces a final text response.

    Args:
        agent_name: Agent name (without the ``agent_`` prefix).
        task: The task or question to delegate.
        context: Optional additional context or constraints.

    Returns:
        Dict with ``success``, ``agent``, and ``response`` (or ``error``).
    """
    if _agent_registry is None or _agent_llm_pool is None:
        return {"success": False, "error": "Agent execution not configured."}

    agent = _agent_registry.get(agent_name)
    if agent is None:
        available = [a.name for a in _agent_registry.get_all()]
        return {
            "success": False,
            "error": f"Unknown agent: {agent_name!r}",
            "available_agents": available,
        }

    # Build messages: system prompt from agent instructions, user prompt from task
    user_content = task
    if context:
        user_content = f"{task}\n\nAdditional context:\n{context}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": agent.instructions},
        {"role": "user", "content": user_content},
    ]

    # Pick the first available LLM from the pool
    if not _agent_llm_pool:
        return {"success": False, "error": "No LLM endpoints available."}

    llm = _agent_llm_pool[0]

    # Build scoped tool schemas for this agent
    tool_schemas = _build_agent_tool_schemas(agent)
    extra: dict[str, Any] | None = {"tools": tool_schemas} if tool_schemas else None

    logger.info(
        "Executing agent %r (temperature=%.1f, tools=%d) — task: %.100s",
        agent_name,
        agent.temperature,
        len(tool_schemas),
        task,
    )

    try:
        result = await llm.chat_completions(
            messages,
            max_tokens=2048,
            temperature=agent.temperature,
            stream=False,
            extra=extra,
        )

        # ── Sub-agent tool-call loop ──────────────────────────────────────
        # If the sub-agent wants to call tools, execute them and re-query
        # until it produces a final text response (or we hit the cap).
        iteration = 0
        while iteration < _MAX_AGENT_TOOL_ITERATIONS:
            choices = result.get("choices", [])
            if not choices:
                break
            msg = choices[0].get("message", {})
            tool_calls = msg.get("tool_calls")
            if not tool_calls:
                break  # no more tool calls — done

            iteration += 1
            logger.info(
                "Agent %r tool-call iteration %d — %d call(s)",
                agent_name,
                iteration,
                len(tool_calls),
            )

            # Append the assistant message (with tool_calls) to the conversation
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if msg.get("content"):
                assistant_msg["content"] = msg["content"]
            assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            # Execute each tool call and append results
            for tc in tool_calls:
                fn = tc.get("function", {})
                tc_name = fn.get("name", "")
                tc_id = tc.get("id", tc_name)

                # Parse arguments (may be JSON string or already dict)
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        tc_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        tc_args = {}
                else:
                    tc_args = raw_args

                # Only allow tools in the agent's scope
                allowed_names = {s.get("function", {}).get("name") for s in tool_schemas}
                if tc_name not in allowed_names:
                    tool_result = {
                        "success": False,
                        "error": f"Tool {tc_name!r} not allowed for agent {agent_name!r}.",
                    }
                else:
                    tool_result = await execute_tool_call(tc_name, tc_args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": tc_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                })

            # Re-query the LLM with the updated conversation
            result = await llm.chat_completions(
                messages,
                max_tokens=2048,
                temperature=agent.temperature,
                stream=False,
                extra=extra,
            )

        if iteration >= _MAX_AGENT_TOOL_ITERATIONS:
            logger.warning(
                "Agent %r hit tool-call iteration cap (%d).",
                agent_name,
                _MAX_AGENT_TOOL_ITERATIONS,
            )

        # ── Extract final text ────────────────────────────────────────────
        choices = result.get("choices", [])
        if not choices:
            _store_routing_outcome(task, agent_name, False, 0, 0, context)
            return {
                "success": False,
                "error": "Agent LLM returned no choices.",
                "agent": agent_name,
            }

        msg = choices[0].get("message", {})
        content = msg.get("content") or msg.get("reasoning_content") or ""

        logger.info(
            "Agent %r completed — response length: %d chars, tool iterations: %d",
            agent_name,
            len(content),
            iteration,
        )

        _store_routing_outcome(task, agent_name, True, len(content), iteration, context)

        return {
            "success": True,
            "agent": agent_name,
            "agent_description": agent.description,
            "response": content,
        }

    except Exception as exc:
        logger.error("execute_agent %s: %s", agent_name, exc)
        _store_routing_outcome(task, agent_name, False, 0, 0, context)
        return {"success": False, "error": str(exc), "agent": agent_name}


def _store_routing_outcome(
    task: str,
    agent_name: str,
    success: bool,
    response_length: int,
    tool_iterations: int,
    context: Optional[str],
) -> None:
    """Fire-and-forget: store agent dispatch outcome in routing memory."""
    if _agent_routing_memory is None:
        return
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(
            _agent_routing_memory.store_outcome(
                task=task,
                agent_name=agent_name,
                success=success,
                response_length=response_length,
                tool_iterations=tool_iterations,
                context=context,
            )
        )
    except RuntimeError:
        # No running event loop (shouldn't happen in production)
        pass


async def execute_tool_call(
    tool_name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Dispatch *tool_name* with *arguments*; always returns a dict."""
    
    # Handle skill tool calls (format: skill_<name>)
    if tool_name.startswith("skill_"):
        skill_name = tool_name[6:]
        input_val = arguments.get("input", "")
        context = arguments.get("context")
        return await execute_skill(skill_name, input_val, context)

    # Handle agent tool calls (format: agent_<name>)
    if tool_name.startswith("agent_"):
        agent_name = tool_name[6:]
        task = arguments.get("task", "")
        context = arguments.get("context")
        return await execute_agent(agent_name, task, context)

    if tool_name not in _EXECUTORS:
        logger.error("Unknown tool: %s", tool_name)
        return {"success": False, "error": f"Unknown tool: {tool_name!r}"}
    try:
        result = await _EXECUTORS[tool_name](**arguments)
        logger.debug("tool %s → ok", tool_name)
        return result
    except TypeError as exc:
        logger.error("tool %s bad args: %s", tool_name, exc)
        return {"success": False, "error": f"Bad arguments: {exc}", "tool": tool_name}
    except Exception as exc:
        logger.error("tool %s failed: %s", tool_name, exc)
        return {"success": False, "error": str(exc), "tool": tool_name}
