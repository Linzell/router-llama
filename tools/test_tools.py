#!/usr/bin/env python3
"""
Quick test script to verify all tools are working.
"""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import AVAILABLE_TOOLS, ToolRegistry, execute_tool_call


async def test_all_tools():
    """Test all enabled tools."""
    print("=" * 60)
    print("Router-Llama Tools - Quick Test")
    print("=" * 60)
    
    # Test 1: Check available tools
    print(f"\n✓ Available tools: {len(AVAILABLE_TOOLS)}")
    for name in sorted(AVAILABLE_TOOLS.keys()):
        print(f"  - {name}")
    
    # Test 2: Check registry
    registry = ToolRegistry()
    enabled = registry.get_enabled_tools()
    print(f"\n✓ Enabled tools: {len(enabled)}")
    
    # Test 3: Test a few tools
    test_cases = [
        ("get_current_datetime", {"timezone": "UTC"}),
        ("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}),
        ("convert_units", {"value": 100, "from_unit": "km", "to_unit": "miles"}),
        ("calculator", {"expression": "2 + 2"}),
    ]
    
    print("\n✓ Testing tool execution:")
    for tool_name, params in test_cases:
        try:
            result = await execute_tool_call(tool_name, params)
            status = "✓" if result.get("success") else "✗"
            print(f"  {status} {tool_name}: {result.get('success', False)}")
            if not result.get("success"):
                print(f"    Error: {result.get('error')}")
        except Exception as exc:
            print(f"  ✗ {tool_name}: Exception - {exc}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(test_all_tools())
