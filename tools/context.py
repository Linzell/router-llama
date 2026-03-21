"""
router-llama / tools/context.py

Async-safe per-request context for tool executors.

Why ContextVar?
───────────────
Tool executors run inside the same asyncio Task as the FastAPI request handler.
Python's contextvars.ContextVar is copied per-Task, so every concurrent request
gets its own isolated slot — no locks, no global state, no race conditions.

Usage
─────
In the request handler (chat.py):
    from tools.context import set_request_context
    set_request_context(client_ip="1.2.3.4")

In any tool executor:
    from tools.context import get_client_ip
    ip = get_client_ip()   # "1.2.3.4" or None
"""

from __future__ import annotations

import contextvars
from typing import Optional

# ── Context variables ─────────────────────────────────────────────────────────

# The real client IP extracted from the HTTP request (after proxy unwrapping).
# None when the request context has not been set (e.g. direct executor tests).
_client_ip: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "client_ip", default=None
)


# ── Public API ────────────────────────────────────────────────────────────────


def set_request_context(*, client_ip: Optional[str]) -> None:
    """
    Store per-request values in the current async task's context.

    Call this once at the top of each request handler, before any tool
    execution can be triggered.

    Args:
        client_ip: The real client IP address (after X-Forwarded-For unwrapping),
                   or None if it could not be determined.
    """
    _client_ip.set(client_ip)


def get_client_ip() -> Optional[str]:
    """
    Return the client IP stored for the current request, or None.

    Returns None when:
    - Called outside a request context (e.g. unit tests, CLI scripts).
    - The request handler did not call set_request_context().
    - The IP could not be determined from the request.
    """
    return _client_ip.get()


def clear_request_context() -> None:
    """
    Reset all context variables to their defaults.

    Useful in test teardown to prevent state leaking between test cases
    that share the same thread/event-loop.
    """
    _client_ip.set(None)
