"""
router-llama / models/agent_memory.py

Memory-weighted agent routing.

Stores agent dispatch outcomes in a dedicated Qdrant collection so that
future routing decisions can be informed by past experience.  When the
main LLM is about to decide which agent to invoke, we search this
collection for semantically similar past tasks and inject a compact
routing hint into the system prompt.

The collection uses the same embedding model and Qdrant instance as the
conversation memory system — no extra infrastructure required.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Optional

from qdrant_client import AsyncQdrantClient, models as qdrant_models

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_COLLECTION = "llama_agent_routing"

# How many past outcomes to retrieve for building the routing hint
_HINT_TOP_K = 10

# Minimum response length (chars) to count as a "useful" outcome
_MIN_USEFUL_RESPONSE = 50

# Maximum age (seconds) of outcomes to consider (90 days)
_MAX_AGE_SECONDS = 90 * 86_400


class AgentRoutingMemory:
    """Stores and retrieves agent dispatch outcomes for routing bias.

    Each record captures:
    - The user task (embedded as the vector)
    - Which agent handled it
    - Whether it succeeded
    - Quality signals (response length, tool iterations)
    - Timestamp for recency weighting

    On retrieval, we aggregate past outcomes for similar tasks and build
    a compact text hint the main LLM can use to choose better agents.
    """

    def __init__(
        self,
        qdrant_async: AsyncQdrantClient,
        embed_fn,
        vector_dim: int = 384,
    ) -> None:
        """
        Args:
            qdrant_async: Shared async Qdrant client (from MemoryManager).
            embed_fn: Async callable(text) → list[float].  We accept this
                      as a closure so the caller can wire up the embedding
                      model however they want (e.g. thread-pool dispatch).
            vector_dim: Embedding dimension (must match embed_fn output).
        """
        self._qdrant = qdrant_async
        self._embed = embed_fn
        self._vector_dim = vector_dim
        self._initialized = False

    # ── Initialization ────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Create the Qdrant collection if it doesn't exist."""
        try:
            collections = await self._qdrant.get_collections()
            existing = {c.name for c in collections.collections}
            if _COLLECTION not in existing:
                await self._qdrant.create_collection(
                    collection_name=_COLLECTION,
                    vectors_config=qdrant_models.VectorParams(
                        size=self._vector_dim,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection %r (dim=%d)",
                    _COLLECTION,
                    self._vector_dim,
                )
            else:
                logger.info("Qdrant collection %r already exists", _COLLECTION)
            self._initialized = True
        except Exception as exc:
            logger.error("Failed to initialize agent routing memory: %s", exc)

    # ── Store ─────────────────────────────────────────────────────────────────

    async def store_outcome(
        self,
        task: str,
        agent_name: str,
        success: bool,
        response_length: int = 0,
        tool_iterations: int = 0,
        context: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Store an agent dispatch outcome for future routing bias.

        Args:
            task: The user's original task text (embedded as the vector).
            agent_name: Which agent was invoked.
            success: Whether execute_agent() returned success=True.
            response_length: Length of the agent's response in chars.
            tool_iterations: Number of tool-call loop iterations used.
            context: Optional additional context that was provided.
            session_id: Optional session ID for traceability.
        """
        if not self._initialized:
            logger.debug("Agent routing memory not initialized, skipping store")
            return

        try:
            vector = await self._embed(task)
            if vector is None:
                return

            useful = success and response_length >= _MIN_USEFUL_RESPONSE

            point = qdrant_models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "task": task[:500],  # cap for storage
                    "agent_name": agent_name,
                    "success": success,
                    "useful": useful,
                    "response_length": response_length,
                    "tool_iterations": tool_iterations,
                    "context": (context or "")[:200],
                    "session_id": session_id or "",
                    "created_at": time.time(),
                },
            )

            await self._qdrant.upsert(
                collection_name=_COLLECTION,
                points=[point],
            )
            logger.debug(
                "Stored routing outcome: agent=%s success=%s useful=%s task=%.80s",
                agent_name,
                success,
                useful,
                task,
            )
        except Exception as exc:
            logger.warning("Failed to store routing outcome: %s", exc)

    # ── Retrieve ──────────────────────────────────────────────────────────────

    async def get_routing_hint(
        self,
        query: str,
        available_agents: list[str],
        top_k: int = _HINT_TOP_K,
    ) -> str:
        """Build a compact routing hint from past outcomes for similar tasks.

        Returns a short text block suitable for injection into the system
        prompt.  Returns empty string if no relevant history is found.

        Args:
            query: The current user query / task.
            available_agents: List of agent names currently registered.
            top_k: Max number of past outcomes to consider.

        Returns:
            A string like::

                Agent routing hints (from similar past tasks):
                - researcher: 4/5 useful (avg 1200 chars), used search tools
                - code-reviewer: 2/2 useful (avg 800 chars), analysis only
        """
        if not self._initialized:
            return ""

        try:
            vector = await self._embed(query)
            if vector is None:
                return ""

            # Query similar past tasks
            cutoff = time.time() - _MAX_AGE_SECONDS
            results = await self._qdrant.query_points(
                collection_name=_COLLECTION,
                query=vector,
                limit=top_k,
                query_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="created_at",
                            range=qdrant_models.Range(gte=cutoff),
                        ),
                    ]
                ),
            )

            points = results.points if hasattr(results, "points") else []
            if not points:
                return ""

            # Aggregate per agent
            stats: dict[str, dict[str, Any]] = {}
            for pt in points:
                p = pt.payload
                name = p.get("agent_name", "")
                if name not in stats:
                    stats[name] = {
                        "total": 0,
                        "useful": 0,
                        "total_chars": 0,
                        "total_tool_iters": 0,
                    }
                s = stats[name]
                s["total"] += 1
                if p.get("useful"):
                    s["useful"] += 1
                s["total_chars"] += p.get("response_length", 0)
                s["total_tool_iters"] += p.get("tool_iterations", 0)

            if not stats:
                return ""

            # Build compact hint
            lines = ["Agent routing hints (from similar past tasks):"]
            # Sort by usefulness ratio, then by total count
            for name, s in sorted(
                stats.items(),
                key=lambda x: (x[1]["useful"] / max(x[1]["total"], 1), x[1]["total"]),
                reverse=True,
            ):
                if name not in available_agents:
                    continue  # skip agents that are no longer registered
                avg_chars = s["total_chars"] // max(s["total"], 1)
                avg_tools = s["total_tool_iters"] / max(s["total"], 1)
                tool_note = f", avg {avg_tools:.0f} tool calls" if avg_tools > 0 else ""
                lines.append(
                    f"- {name}: {s['useful']}/{s['total']} useful "
                    f"(avg {avg_chars} chars{tool_note})"
                )

            if len(lines) <= 1:
                return ""  # no matching agents in current registry

            return "\n".join(lines)

        except Exception as exc:
            logger.warning("Failed to get routing hint: %s", exc)
            return ""

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def stats(self) -> dict[str, Any]:
        """Return basic stats about the routing memory collection."""
        if not self._initialized:
            return {"initialized": False}
        try:
            info = await self._qdrant.get_collection(_COLLECTION)
            return {
                "initialized": True,
                "collection": _COLLECTION,
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
            }
        except Exception as exc:
            return {"initialized": True, "error": str(exc)}
