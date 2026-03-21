"""
Tools: brave_web_search and brave_news_search
"""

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


async def brave_web_search(query: str, count: int = 5) -> dict:
    """
    Execute brave_web_search tool.
    Requires BRAVE_API_KEY environment variable.
    """
    import os
    import httpx

    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "error": "BRAVE_API_KEY not set.", "query": query}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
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
    except Exception as exc:
        return {"success": False, "error": str(exc), "query": query}


async def brave_news_search(query: str, count: int = 5, freshness: str = "pd") -> dict:
    """
    Execute brave_news_search tool.
    Requires BRAVE_API_KEY environment variable.
    """
    import os
    import httpx

    api_key = os.getenv("BRAVE_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "error": "BRAVE_API_KEY not set.", "query": query}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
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
    except Exception as exc:
        return {"success": False, "error": str(exc), "query": query}


# Export both tools
AVAILABLE_TOOLS = {
    "brave_web_search": TOOL_BRAVE_WEB_SEARCH,
    "brave_news_search": TOOL_BRAVE_NEWS_SEARCH,
}
