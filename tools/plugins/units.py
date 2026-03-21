"""
Tool: convert_units
"""

TOOL_CONVERT_UNITS = {
    "type": "function",
    "function": {
        "name": "convert_units",
        "description": "Convert between different units of measurement (length, weight, temperature, volume, area, speed).",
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


async def execute(value: float, from_unit: str, to_unit: str) -> dict:
    """
    Execute convert_units tool.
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
        "gram": 0.001, "grams": 1, "g": 0.001,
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
        # Temperature special cases
        temp_units = ["celsius", "fahrenheit", "kelvin", "c", "f", "k"]
        if from_unit in temp_units and to_unit in temp_units:
            if from_unit in ["celsius", "c"]:
                c = value
            elif from_unit in ["fahrenheit", "f"]:
                c = (value - 32) * 5/9
            else:
                c = value - 273.15

            if to_unit in ["celsius", "c"]:
                result = c
            elif to_unit in ["fahrenheit", "f"]:
                result = (c * 9/5) + 32
            else:
                result = c + 273.15

            return {
                "success": True,
                "from": {"value": value, "unit": from_unit},
                "to": {"value": round(result, 4), "unit": to_unit},
                "category": "temperature",
            }

        # Try length
        if from_unit in length_to_meters and to_unit in length_to_meters:
            meters = value * length_to_meters[from_unit]
            result = meters / length_to_meters[to_unit]
            return {"success": True, "from": {"value": value, "unit": from_unit}, "to": {"value": round(result, 6), "unit": to_unit}, "category": "length"}

        # Try weight
        if from_unit in weight_to_kg and to_unit in weight_to_kg:
            kg = value * weight_to_kg[from_unit]
            result = kg / weight_to_kg[to_unit]
            return {"success": True, "from": {"value": value, "unit": from_unit}, "to": {"value": round(result, 6), "unit": to_unit}, "category": "weight"}

        # Try volume
        if from_unit in volume_to_liters and to_unit in volume_to_liters:
            liters = value * volume_to_liters[from_unit]
            result = liters / volume_to_liters[to_unit]
            return {"success": True, "from": {"value": value, "unit": from_unit}, "to": {"value": round(result, 6), "unit": to_unit}, "category": "volume"}

        # Try area
        if from_unit in area_to_sqm and to_unit in area_to_sqm:
            sqm = value * area_to_sqm[from_unit]
            result = sqm / area_to_sqm[to_unit]
            return {"success": True, "from": {"value": value, "unit": from_unit}, "to": {"value": round(result, 6), "unit": to_unit}, "category": "area"}

        # Try speed
        if from_unit in speed_to_ms and to_unit in speed_to_ms:
            ms = value * speed_to_ms[from_unit]
            result = ms / speed_to_ms[to_unit]
            return {"success": True, "from": {"value": value, "unit": from_unit}, "to": {"value": round(result, 6), "unit": to_unit}, "category": "speed"}

        return {"success": False, "error": f"Unsupported conversion: {from_unit} to {to_unit}"}

    except Exception as exc:
        return {"success": False, "error": str(exc)}
