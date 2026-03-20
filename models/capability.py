"""
router-llama / models/capability.py

Model capability tracking — Phase 1 stub, Phase 2/3-ready.

Architecture overview
─────────────────────
This module introduces two constructs that grow across the roadmap phases:

  ModelCapability    — enum of modalities a model endpoint can handle.
  CapabilityRegistry — maps each capability to the endpoints that support it.

Phase 1 (this file)
  The registry is a lightweight stub: capabilities are registered manually at
  startup and queried synchronously.  In Phase 1 the VISION list is always
  empty, so the router answers "no vision model available" immediately without
  any network calls.

Phase 2 (future — background health-check loop)
  The registry will grow a background asyncio task that polls every registered
  endpoint's GET /health and GET /v1/models, updates the capability map, and
  marks endpoints as online/offline.  The public query API (has_capability,
  pick_endpoint) stays identical so chat.py needs no changes.

Phase 3 (future — vision routing)
  When a vision model is deployed its endpoint is added to the registry via
  register(url, {ModelCapability.VISION}, index).  The router then routes
  image requests there automatically through the same query API.

Public API (stable across phases)
──────────────────────────────────
  ModelCapability                       — CHAT | VISION | STT | TTS
  CapabilityRegistry.register()         — add an endpoint for a capability set
  CapabilityRegistry.has_capability()   — True if any online endpoint supports it
  CapabilityRegistry.pick_endpoint()    — return the best online endpoint or None
  CapabilityRegistry.all_endpoints()    — snapshot list for /v1/models
  CapabilityRegistry.summary()          — compact dict for /health and logs
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


# ── Capability enum ───────────────────────────────────────────────────────────


class ModelCapability(str, Enum):
    """
    Modalities / task types that a model endpoint can handle.

    Each value is also a plain string so it serialises to JSON directly
    (e.g. in GET /v1/models capability flags).
    """

    CHAT = "chat"
    """Standard text-in / text-out chat completion.  Every LLM supports this."""

    VISION = "vision"
    """
    Accepts image_url content parts alongside text.
    Requires a multimodal model: Qwen2.5-VL, LLaVA, MiniCPM-V, etc.
    """

    STT = "stt"
    """
    Speech-to-text transcription.
    Audio arrives as base64 or a file path; returns a transcript string.
    (Phase 4 — not yet implemented.)
    """

    TTS = "tts"
    """
    Text-to-speech synthesis.
    (Phase 4 — not yet implemented.)
    """


# ── Endpoint metadata ─────────────────────────────────────────────────────────


class EndpointInfo:
    """
    Lightweight value object that describes one registered model endpoint.

    Attributes
    ──────────
    url          : Full base URL, e.g. ``http://localhost:8001``.
    capabilities : Frozenset of capabilities this endpoint supports.
    index        : 0-based pool index (mirrors LLMRouter.index).  Used to
                   pick the matching LLMRouter from app.state.llm_pool.
    online       : Whether the endpoint is currently considered reachable.
                   Phase 1: always True (operator config is trusted).
                   Phase 2: updated by the background health-check loop.
    """

    def __init__(
        self,
        url: str,
        capabilities: set[ModelCapability],
        index: int,
        *,
        online: bool = True,
    ) -> None:
        self.url: str = url.rstrip("/")
        self.capabilities: frozenset[ModelCapability] = frozenset(capabilities)
        self.index: int = index
        self.online: bool = online

    # ── Helpers ───────────────────────────────────────────────────────────────

    def supports(self, cap: ModelCapability) -> bool:
        """Return True when this endpoint supports *cap*."""
        return cap in self.capabilities

    def to_dict(self) -> dict:
        """Serialisable snapshot — used by GET /v1/models and /health."""
        return {
            "url": self.url,
            "index": self.index,
            "capabilities": sorted(c.value for c in self.capabilities),
            "online": self.online,
        }

    def __repr__(self) -> str:  # pragma: no cover
        caps = ", ".join(sorted(c.value for c in self.capabilities))
        return (
            f"EndpointInfo(url={self.url!r}, caps=[{caps}], "
            f"index={self.index}, online={self.online})"
        )


# ── Registry ──────────────────────────────────────────────────────────────────


class CapabilityRegistry:
    """
    Central catalogue of what each model endpoint can do.

    Phase 1 — manual registration only
    ────────────────────────────────────
    Endpoints are registered at startup (lifespan) based on env-var config.
    Every MODEL_ENDPOINT_N is registered with {CHAT}.
    VISION (and future STT/TTS) endpoints are registered via dedicated config
    keys (e.g. ``VISION_MODEL_ENDPOINT`` — Phase 3).

    In Phase 1 the VISION list is always empty, so ``has_capability(VISION)``
    returns False and the router responds immediately with a graceful message
    without touching any upstream server.

    Phase 2 extensions (backwards-compatible, planned)
    ────────────────────────────────────────────────────
    • ``start_health_loop(app)`` — asyncio background task that polls
      GET /health on each registered endpoint and updates ``online`` flags.
    • ``auto_discover(url)`` — calls GET /v1/models, reads the
      ``capabilities`` field if present, and calls ``register()`` for each.

    Thread / async safety
    ─────────────────────
    Phase 1 writes happen only once at startup (single-threaded lifespan),
    so no locking is needed.  Phase 2 will wrap ``_by_capability`` mutations
    with an ``asyncio.Lock`` when background writes are introduced.
    """

    def __init__(self) -> None:
        # Keyed by capability → ordered list of EndpointInfo objects.
        # Ordering matters: pick_endpoint() returns the first *online* entry.
        self._by_capability: dict[ModelCapability, list[EndpointInfo]] = {
            cap: [] for cap in ModelCapability
        }
        # Full index of every registered endpoint keyed by URL (dedup guard).
        self._all: dict[str, EndpointInfo] = {}

    # ── Registration ─────────────────────────────────────────────────────────

    def register(
        self,
        url: str,
        capabilities: set[ModelCapability],
        index: int,
        *,
        online: bool = True,
    ) -> "EndpointInfo":
        """
        Add or update an endpoint in the registry.

        If *url* is already registered the existing entry is replaced
        so calling register() twice with the same URL is idempotent.

        Args:
            url          : Full base URL of the endpoint (trailing slash stripped).
            capabilities : Set of ModelCapability values this endpoint supports.
            index        : 0-based pool index matching LLMRouter.index.
            online       : Initial online state (default True — Phase 1 trusts config).

        Returns:
            The newly created EndpointInfo object.
        """
        info = EndpointInfo(
            url=url, capabilities=capabilities, index=index, online=online
        )

        # Dedup: remove any previous entry for this URL before re-inserting.
        existing = self._all.pop(url.rstrip("/"), None)
        if existing is not None:
            for cap_list in self._by_capability.values():
                try:
                    cap_list.remove(existing)
                except ValueError:
                    pass

        self._all[info.url] = info
        for cap in capabilities:
            self._by_capability[cap].append(info)

        logger.debug("CapabilityRegistry: registered %r", info)
        return info

    # ── Queries ───────────────────────────────────────────────────────────────

    def has_capability(self, cap: ModelCapability) -> bool:
        """
        Return True when at least one *online* endpoint supports *cap*.

        This is the primary gate used by the router:

            if not registry.has_capability(ModelCapability.VISION):
                # no vision model → OCR path or graceful reject

        Args:
            cap: The capability to query.

        Returns:
            True if an online endpoint for *cap* exists, False otherwise.
        """
        return any(ep.online for ep in self._by_capability.get(cap, []))

    def pick_endpoint(self, cap: ModelCapability) -> Optional["EndpointInfo"]:
        """
        Return the first online endpoint that supports *cap*, or None.

        Ordering is insertion order (FIFO).  Phase 2 will add a scoring
        function (latency, queue depth) to pick the best endpoint instead.

        Args:
            cap: The capability required.

        Returns:
            EndpointInfo if an online endpoint exists, None otherwise.
        """
        for ep in self._by_capability.get(cap, []):
            if ep.online:
                return ep
        return None

    def all_endpoints(self) -> list["EndpointInfo"]:
        """
        Return a snapshot of every registered endpoint (all capabilities).

        The list is sorted by index for deterministic output in GET /v1/models.
        """
        return sorted(self._all.values(), key=lambda ep: ep.index)

    def summary(self) -> dict:
        """
        Return a compact, serialisable summary for /health and startup logs.

        Example output::

            {
                "chat":   {"count": 2, "online": 2},
                "vision": {"count": 0, "online": 0},
                "stt":    {"count": 0, "online": 0},
                "tts":    {"count": 0, "online": 0},
            }
        """
        result: dict[str, dict] = {}
        for cap, eps in self._by_capability.items():
            result[cap.value] = {
                "count": len(eps),
                "online": sum(1 for ep in eps if ep.online),
            }
        return result

    def __repr__(self) -> str:  # pragma: no cover
        parts = [
            f"{cap.value}={len(eps)}" for cap, eps in self._by_capability.items() if eps
        ]
        return f"CapabilityRegistry({', '.join(parts)})"
