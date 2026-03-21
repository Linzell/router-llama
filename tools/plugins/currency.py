"""
Tool: convert_currency
"""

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


async def execute(amount: float, from_currency: str, to_currency: str) -> dict:
    """
    Execute convert_currency using exchangerate-api.com (free, no API key).
    """
    import httpx

    url = f"https://open.er-api.com/v6/latest/{from_currency.upper()}"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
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
    except Exception as exc:
        return {"success": False, "error": str(exc)}
