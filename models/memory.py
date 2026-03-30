"""
router-llama / models/memory.py
Two-tier conversation memory:
  Short-term : Redis list  — recent turns per session, capped at max_history
  Long-term  : Qdrant      — semantic vector store, searched at query time

Memory storage strategy (organic — no keyword gate)
────────────────────────────────────────────────────
Previous behaviour required the user to say "remember", "save", or "note that"
to trigger Qdrant storage.  This was too brittle: most useful context was
silently discarded.

New behaviour:
  1. Every substantive exchange (user + assistant, above MIN_STORE_CHARS) is
     a candidate for long-term storage.
  2. Before writing, we run a similarity dedup: if an existing point scores
     above DEDUP_THRESHOLD (cosine similarity) against the candidate text,
     we skip the write.  This prevents the same fact accumulating as dozens
     of near-duplicate vectors.
  3. We store a rich text block that includes both sides of the exchange so
     the retrieved snippet gives the model full context, not just the query.
  4. Explicitly flagged facts ("remember …", "save …", "note that …") are
     always stored regardless of length or similarity — the user's intent
     takes priority over the dedup heuristic.

Reranker (CPU cross-encoder)
─────────────────────────────
search_long_term() now runs a two-stage retrieval:
  Stage 1 — Qdrant ANN: fetch RERANKER_FETCH_MULTIPLIER × k candidates via
             the existing bi-encoder similarity search (fast, approximate).
  Stage 2 — Cross-encoder rerank: score every candidate against the raw
             query with a lightweight MiniLM cross-encoder running on CPU
             (~15 ms for a batch of 12).  Return the top-k by cross-encoder
             score.

The cross-encoder is lazy-loaded on first call and cached for the lifetime
of the MemoryManager instance.  If the model fails to load (e.g. offline
environment) search_long_term degrades gracefully to the original
bi-encoder ranking.

Tunables (module-level constants):
  RERANKER_MODEL            — HuggingFace model id for the cross-encoder.
                              Swap for the TinyBERT variant for ~4 ms speed.
  RERANKER_FETCH_MULTIPLIER — How many extra candidates to pull from Qdrant
                              before reranking.  Higher = better recall at the
                              cost of a larger rerank batch.
  RERANKER_ENABLED          — Set to False to skip reranking entirely and
                              fall back to bi-encoder order (useful for tests
                              or resource-constrained deployments).

Performance optimisations (v2)
───────────────────────────────
  • redis.asyncio (aioredis)  — non-blocking Redis I/O; short-term helpers
                                are now async and never stall the event loop.
  • AsyncQdrantClient         — non-blocking Qdrant I/O for dedup checks and
                                direct upserts; QdrantVectorStore keeps a sync
                                client for langchain similarity_search (run
                                in a thread-pool executor).
  • Single embedding pass     — add_to_long_term() embeds text ONCE and
                                passes the pre-computed vector to both the
                                dedup check and the Qdrant upsert, halving
                                CPU time on every write.
  • asyncio.gather retrieval  — build_context_messages() fires get_short_term
                                (Redis) and search_long_term (Qdrant + rerank)
                                concurrently, cutting retrieval latency to
                                max(redis_ms, qdrant_ms) instead of their sum.
  • Executor for CPU work     — similarity_search() and reranker.predict() are
                                CPU-bound; both are dispatched to the default
                                ThreadPoolExecutor so the event loop is never
                                blocked during inference.

Fixes vs previous version:
  - MemoryManager now accepts constructor args instead of bare os.getenv calls
  - add_to_short_term no longer crashes on empty conversation_history
  - get_short_term: removed stale .decode() (redis client uses decode_responses=True)
  - add_to_long_term: uses _get_embeddings() instead of always-None self.embedding_model
  - Qdrant vector dim is derived from the model at runtime, not hard-coded to 384
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from enum import IntEnum
from typing import Any, Optional, Union

import qdrant_client
import redis.asyncio as aioredis
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qdrant_models
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# ── Tunables ──────────────────────────────────────────────────────────────────

# Minimum combined character length of user+assistant text before we even
# consider storing the exchange.  Filters out trivial one-liners like "ok" / "thanks".
MIN_STORE_CHARS: int = 50

# Cosine similarity threshold for deduplication.
# If the closest existing point scores >= this value, we skip the write.
DEDUP_THRESHOLD: float = 0.95

# Keywords that bypass the dedup check — explicit user intent wins.
_EXPLICIT_STORE_KEYWORDS: tuple[str, ...] = ("remember", "save", "note that")


def _importance_to_ttl_days(importance: float) -> int:
    """
    Convert importance score (0.0-1.0) to TTL in days.

    Scale:
      0.0-0.3 → 1 day   (trivial/greetings)
      0.3-0.6 → 7 days  (normal conversation)
      0.6-0.8 → 30 days (important facts)
      0.8-1.0 → 90 days (critical personal info)
    """
    if importance < 0.3:
        return 1
    elif importance < 0.6:
        return 7
    elif importance < 0.8:
        return 30
    else:
        return 90


def _calculate_importance(
    user_content: str,
    assistant_content: str,
    explicit: bool,
) -> float:
    """
    Calculate importance score (0.0-1.0) for memory TTL.

    Factors:
      - Explicit store keywords → +0.4
      - Content length → 0.0-0.2 (longer = more important)
      - Contains personal info patterns → +0.1
      - Tool usage detected → +0.1
    """
    importance = 0.4

    if explicit:
        importance = 0.8

    length = len(user_content) + len(assistant_content)
    length_score = min(0.2, length / 5000)
    importance += length_score

    personal_patterns = [
        "name", "phone", "email", "address", "birthday", "birthdate",
        "preference", "favorite", "allergic", "medical", "doctor",
    ]
    if any(p in user_content.lower() for p in personal_patterns):
        importance += 0.1

    return min(1.0, importance)

# Collection name in Qdrant.
_COLLECTION = "llama_memories"
_LESSONS_COLLECTION = "llama_lessons"
_INSIGHTS_COLLECTION = "llama_insights"

# Memory layers for hierarchical organization (H-MEM inspired)
class MemoryLayer(IntEnum):
    RAW_EXCHANGE = 1
    EXTRACTED_FACTS = 2
    ABSTRACTED_INSIGHTS = 3

# Access tracking thresholds
ACCESS_COUNT_PROMOTE_THRESHOLD = 3
ACCESS_COUNT_TTL_EXTEND_THRESHOLD = 5
DAYS_UNTIL_ACCESS_TRACK_RESET = 30

# Query complexity patterns
COMPLEXITY_KEYWORDS = [
    "why", "how", "explain", "think", "consider", "analyze", 
    "compare", "difference", "should", "would", "could",
    "remember", "previous", "past", "before", "when", "where"
]
SIMPLE_FACTUAL_KEYWORDS = [
    "what", "who", "name", "phone", "email", "address", "date", "time"
]

# Known embedding dimensions — avoids a probe call for common models.
_KNOWN_DIMS: dict[str, int] = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "Lajavaness/bilingual-embedding-small": 384,
    "Lajavaness/bilingual-embedding-large": 1024,
}

# Models that require trust_remote_code=True (custom BilingualModel architecture).
_TRUST_REMOTE_CODE: set[str] = {
    "Lajavaness/bilingual-embedding-small",
    "Lajavaness/bilingual-embedding-large",
}

# ── Reranker tunables ─────────────────────────────────────────────────────────

# Cross-encoder model used for reranking.
#
# Speed / quality trade-off (all run on CPU):
#   cross-encoder/ms-marco-TinyBERT-L-2-v2   ~17 MB  ~4 ms/batch   good
#   cross-encoder/ms-marco-MiniLM-L-6-v2     ~90 MB  ~15 ms/batch  better  ← default
#   cross-encoder/ms-marco-MiniLM-L-12-v2   ~130 MB  ~30 ms/batch  best
#
# The model is downloaded once to the HuggingFace cache and reused across
# restarts; no GPU or additional package is required.
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Number of Qdrant candidates to retrieve *before* reranking.
# Effective pool size = k  ×  RERANKER_FETCH_MULTIPLIER.
# Higher values improve recall (the right document is more likely to be in the
# pool) at the cost of a slightly larger cross-encoder batch.
# 4 is a sensible default: for k=3 we score 12 texts (~15 ms on CPU).
RERANKER_FETCH_MULTIPLIER: int = 4

# Set to False to disable reranking entirely (bi-encoder order is preserved).
# Useful for offline environments, unit tests, or latency-sensitive deployments
# that cannot afford even the small cross-encoder overhead.
RERANKER_ENABLED: bool = True


class MemoryManager:
    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        qdrant_api_key: Optional[str] = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_history: int = 7,
        llm: Optional[Any] = None,
    ) -> None:
        # Async Redis client — never blocks the event loop.
        self.redis_client = aioredis.Redis(
            host=redis_host,
            port=redis_port,
            decode_responses=True,
        )
        # Sync QdrantClient — kept exclusively for QdrantVectorStore
        # (langchain_qdrant's similarity_search is synchronous; calls are
        # dispatched to a thread-pool executor so the loop is not blocked).
        self._qdrant_sync = qdrant_client.QdrantClient(
            url=f"http://{qdrant_host}:{qdrant_port}",
            api_key=qdrant_api_key,
            check_compatibility=False,
        )
        # Async QdrantClient — used for all direct Qdrant operations
        # (collection management, dedup query_points, upsert).
        self._qdrant_async = AsyncQdrantClient(
            url=f"http://{qdrant_host}:{qdrant_port}",
            api_key=qdrant_api_key,
            check_compatibility=False,
        )
        self.embedding_model_name = embedding_model
        self.max_history = max_history
        self.vector_store: Optional[QdrantVectorStore] = None
        self._lessons_vector_store: Optional[QdrantVectorStore] = None
        self._insights_vector_store: Optional[QdrantVectorStore] = None
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        # Cross-encoder reranker — populated lazily on first search_long_term call.
        self._reranker: Optional[CrossEncoder] = None
        # Tracks whether the reranker failed to load so we don't retry on
        # every request after a one-time failure.
        self._reranker_unavailable: bool = False
        # LLM for multilingual fact extraction and contradiction detection.
        self._llm = llm

    # ── Init ──────────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Connect to Redis + Qdrant and create the collection if needed."""
        await self.redis_client.ping()

        embeddings = self._get_embeddings()
        vector_dim = self._vector_dim(embeddings)

        if not await self._qdrant_async.collection_exists(_COLLECTION):
            await self._qdrant_async.create_collection(
                collection_name=_COLLECTION,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )

        if not await self._qdrant_async.collection_exists(_LESSONS_COLLECTION):
            await self._qdrant_async.create_collection(
                collection_name=_LESSONS_COLLECTION,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
                timeout=60,
            )

        if not await self._qdrant_async.collection_exists(_INSIGHTS_COLLECTION):
            await self._qdrant_async.create_collection(
                collection_name=_INSIGHTS_COLLECTION,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
                timeout=60,
            )

        # QdrantVectorStore keeps the sync client — its similarity_search is
        # dispatched to a thread-pool executor in search_long_term().
        self.vector_store = QdrantVectorStore(
            client=self._qdrant_sync,
            collection_name=_COLLECTION,
            embedding=embeddings,
        )
        self._lessons_vector_store = QdrantVectorStore(
            client=self._qdrant_sync,
            collection_name=_LESSONS_COLLECTION,
            embedding=embeddings,
        )
        self._insights_vector_store = QdrantVectorStore(
            client=self._qdrant_sync,
            collection_name=_INSIGHTS_COLLECTION,
            embedding=embeddings,
        )
        logger.info(
            "Memory manager ready (dim=%d, model=%s)",
            vector_dim,
            self.embedding_model_name,
        )

    # ── Embeddings ────────────────────────────────────────────────────────────

    def _get_embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy-load and cache the HuggingFace embedding model."""
        if self._embeddings is None:
            model_kwargs: dict = {"device": "cpu"}
            if self.embedding_model_name in _TRUST_REMOTE_CODE:
                model_kwargs["trust_remote_code"] = True
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs=model_kwargs,
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def _vector_dim(self, embeddings: HuggingFaceEmbeddings) -> int:
        """Return the embedding dimension, probing the model if unknown."""
        if self.embedding_model_name in _KNOWN_DIMS:
            return _KNOWN_DIMS[self.embedding_model_name]
        return len(embeddings.embed_query("probe"))

    # ── Reranker ──────────────────────────────────────────────────────────────

    def _get_reranker(self) -> Optional[CrossEncoder]:
        """
        Lazy-load and cache the CPU cross-encoder reranker.

        Returns None (and sets _reranker_unavailable) if the model cannot be
        loaded, so callers degrade gracefully to bi-encoder order.
        """
        if self._reranker is not None:
            return self._reranker
        if self._reranker_unavailable:
            return None
        try:
            self._reranker = CrossEncoder(
                RERANKER_MODEL,
                # Explicit CPU device — no GPU required.
                device="cpu",
                # Cap activation at a reasonable value; MiniLM uses raw logits
                # so sigmoid normalisation makes scores comparable across batches.
                max_length=512,
            )
            logger.info("Reranker loaded: %s (device=cpu)", RERANKER_MODEL)
        except Exception as exc:
            logger.warning(
                "Could not load reranker model '%s': %s — falling back to "
                "bi-encoder ranking.",
                RERANKER_MODEL,
                exc,
            )
            self._reranker_unavailable = True
            return None
        return self._reranker

    async def _rerank(self, query: str, texts: list[str], k: int) -> list[str]:
        """
        Score *texts* against *query* with the cross-encoder and return the
        top-k texts sorted by descending relevance score.

        reranker.predict() is CPU-bound (PyTorch/numpy).  It is dispatched to
        the default ThreadPoolExecutor so the event loop is never blocked
        during inference (~15 ms for a batch of 12 on CPU).

        Args:
            query : the user's current query string.
            texts : candidate snippets retrieved from Qdrant (bi-encoder order).
            k     : number of results to keep after reranking.

        Returns:
            Up to k texts in cross-encoder relevance order (best first).
            Falls back to the original *texts[:k]* slice if the reranker is
            unavailable or raises.
        """
        if not texts:
            return texts

        reranker = self._get_reranker()
        if reranker is None:
            return texts[:k]

        try:
            loop = asyncio.get_running_loop()
            pairs = [(query, text) for text in texts]

            # Run CPU-bound prediction in thread pool — releases the event loop.
            scores_arr = await loop.run_in_executor(None, reranker.predict, pairs)
            scores: list[float] = scores_arr.tolist()

            ranked = sorted(
                zip(scores, texts),
                key=lambda item: item[0],
                reverse=True,
            )
            top_k = [text for _, text in ranked[:k]]

            logger.debug(
                "Reranker: %d candidates → %d results (top score=%.4f)",
                len(texts),
                len(top_k),
                ranked[0][0] if ranked else 0.0,
            )
            return top_k

        except Exception as exc:
            logger.warning(
                "Reranker inference failed (%s) — falling back to bi-encoder order.",
                exc,
            )
            return texts[:k]

    # ── Short-term memory (Redis) ─────────────────────────────────────────────

    async def add_to_short_term(
        self, session_id: str, user_msg: str, assistant_msg: str
    ) -> None:
        """
        Prepend a turn to the Redis list for this session.
        Stored as "user|||assistant" to avoid ambiguity with colons in text.
        """
        key = f"conversation:{session_id}"
        await self.redis_client.lpush(key, f"{user_msg}|||{assistant_msg}")
        await self.redis_client.ltrim(key, 0, self.max_history - 1)

    async def get_short_term(
        self, session_id: str, max_turns: int = 10
    ) -> list[dict[str, str]]:
        """
        Return recent history as an OpenAI-style messages list, oldest-first.
        lpush prepends so lrange returns newest-first; we reverse before returning.

        Args:
            session_id: Session identifier
            max_turns: Maximum number of conversation turns to return (default: 10)
        """
        raw = await self.redis_client.lrange(f"conversation:{session_id}", 0, -1)
        messages: list[dict[str, str]] = []
        for entry in reversed(raw):
            parts = entry.split("|||", 1)
            if len(parts) == 2:
                messages.append({"role": "user", "content": parts[0]})
                messages.append({"role": "assistant", "content": parts[1]})
                # Limit to max_turns pairs
                if len(messages) >= max_turns * 2:
                    break
        return messages

    async def clear_short_term(self, session_id: str) -> None:
        await self.redis_client.delete(f"conversation:{session_id}")

    # ── Long-term memory (Qdrant) ─────────────────────────────────────────────

    async def _is_duplicate(
        self, text: str, vector: Optional[list[float]] = None
    ) -> bool:
        """
        Return True when a sufficiently similar point already exists in Qdrant.

        Accepts an optional pre-computed *vector* to avoid re-embedding when
        the caller (add_to_long_term) already has the vector — this halves
        CPU time on every write path.

        Uses AsyncQdrantClient.query_points() for non-blocking I/O.
        """
        if self.vector_store is None:
            return False
        try:
            if vector is None:
                loop = asyncio.get_running_loop()
                embeddings = self._get_embeddings()
                vector = await loop.run_in_executor(None, embeddings.embed_query, text)
            response = await self._qdrant_async.query_points(
                collection_name=_COLLECTION,
                query=vector,
                limit=1,
                score_threshold=DEDUP_THRESHOLD,
            )
            return len(response.points) > 0
        except Exception as exc:
            logger.warning("Dedup check failed (will store anyway): %s", exc)
            return False

    async def add_to_long_term(
        self,
        text: str,
        session_id: str,
        *,
        force: bool = False,
        importance: float = 0.5,
    ) -> None:
        """
        Store a text snippet as a vector in Qdrant with importance-based TTL.

        TTL calculation:
          - importance 0.0-0.3 → 1 day   (trivial info)
          - importance 0.3-0.6 → 7 days  (normal conversation)
          - importance 0.6-0.8 → 30 days (important facts)
          - importance 0.8-1.0 → 90 days (critical personal info)

        Args:
            text       : the content to embed and store.
            session_id : associated session (stored in payload metadata).
            force      : bypass dedup check (used for explicit user commands).
            importance : 0.0-1.0, affects TTL (default 0.5).
        """
        if self.vector_store is None:
            return

        ttl_days = _importance_to_ttl_days(importance)

        loop = asyncio.get_running_loop()
        embeddings = self._get_embeddings()
        try:
            vector: list[float] = await loop.run_in_executor(
                None, embeddings.embed_query, text
            )
        except Exception as exc:
            logger.warning("Embedding failed, skipping memory write: %s", exc)
            return

        if not force and await self._is_duplicate(text, vector=vector):
            contradiction = await self._find_contradictions(text, vector)
            if contradiction:
                logger.info(
                    "Updating contradictory memory: %s -> %s",
                    contradiction["old_text"][:50],
                    text[:50],
                )
                await self._update_memory(contradiction["point_id"], text, vector, session_id)
                return

            logger.debug(
                "Skipping duplicate memory (similarity >= %.2f)", DEDUP_THRESHOLD
            )
            return

        try:
            await self._qdrant_async.upsert(
                collection_name=_COLLECTION,
                points=[
                    qdrant_models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "page_content": text,
                            "metadata": {"session_id": session_id},
                            "importance": importance,
                            "created_at": time.time(),
                            "ttl": ttl_days * 24 * 3600,
                        },
                    )
                ],
            )
            logger.debug(
                "Stored memory (TTL=%dd, importance=%.1f, %d chars, session=%s)",
                ttl_days,
                importance,
                len(text),
                session_id,
            )
        except Exception as exc:
            logger.warning("Failed to store long-term memory: %s", exc)

    async def store_exchange(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
    ) -> None:
        """
        Organic memory persistence — called after every completed exchange.

        Decision logic:
          1. Skip if the combined text is too short (< MIN_STORE_CHARS).
          2. Calculate importance (0.0-1.0) based on:
             - Explicit store keywords ("remember", "save") → high importance
             - Content length → longer = more important
             - Tool usage → moderate boost
          3. Store with importance-based TTL.

        The stored text joins both sides of the exchange so retrieved
        snippets include the assistant's answer for richer context.
        """
        user_content = (user_content or "").strip()
        assistant_content = (assistant_content or "").strip()

        combined = f"User: {user_content}\nAssistant: {assistant_content}"

        if len(combined) < MIN_STORE_CHARS:
            logger.debug(
                "Exchange too short (%d chars), skipping long-term storage",
                len(combined),
            )
            return

        explicit = any(kw in user_content.lower() for kw in _EXPLICIT_STORE_KEYWORDS)

        importance = _calculate_importance(user_content, assistant_content, explicit)

        await self.add_to_long_term(
            combined, session_id, force=explicit, importance=importance
        )

        if self._llm:
            asyncio.create_task(
                self._async_fact_processing(combined, session_id, explicit, importance)
            )

    async def search_long_term(self, query: str, k: int = 3) -> list[str]:
        """
        Return the k most relevant stored snippets for *query*.

        Two-stage retrieval:
          1. Bi-encoder ANN (Qdrant) — fast, fetches fetch_k candidates where
             fetch_k = k × RERANKER_FETCH_MULTIPLIER (default k×4).
             similarity_search() is synchronous (langchain_qdrant); it is
             dispatched to a thread-pool executor so the event loop is free.
          2. Cross-encoder rerank (CPU MiniLM) — accurate, scores the small
             candidate pool and returns the top-k by relevance.
             reranker.predict() is also dispatched to the executor.

        If RERANKER_ENABLED is False, or if the reranker model is unavailable,
        the method falls back to plain bi-encoder order (original behaviour).

        Args:
            query : the user's current message / query string.
            k     : number of results to return after reranking.

        Returns:
            List of up to k text snippets, best match first.
        """
        if self.vector_store is None:
            return []
        t0 = time.perf_counter()
        try:
            loop = asyncio.get_running_loop()
            if RERANKER_ENABLED:
                fetch_k = k * RERANKER_FETCH_MULTIPLIER
                # Stage 1: ANN search in executor (sync langchain call).
                docs = await loop.run_in_executor(
                    None, self.vector_store.similarity_search, query, fetch_k
                )
                candidates = [d.page_content for d in docs]
                # Stage 2: cross-encoder rerank (also in executor internally).
                results = await self._rerank(query, candidates, k)
            else:
                docs = await loop.run_in_executor(
                    None, self.vector_store.similarity_search, query, k
                )
                results = [d.page_content for d in docs]

            logger.debug(
                "search_long_term: %.0fms → %d results",
                (time.perf_counter() - t0) * 1000,
                len(results),
            )
            return results
        except Exception as exc:
            logger.warning("Qdrant search error: %s", exc)
            return []

    async def search_long_term_with_scores(
        self, query: str, k: int = 3
    ) -> list[tuple[str, float]]:
        """
        Like search_long_term() but also returns the cross-encoder relevance
        score for each result, useful for debugging and evaluation.

        Also tracks access counts for memory promotion logic.

        Returns:
            List of (text, score) tuples, sorted by descending score.
            When the reranker is disabled or unavailable, scores are the raw
            cosine similarities returned by Qdrant.
        """
        if self.vector_store is None:
            return []
        try:
            loop = asyncio.get_running_loop()
            if RERANKER_ENABLED:
                fetch_k = k * RERANKER_FETCH_MULTIPLIER
                docs = await loop.run_in_executor(
                    None, self.vector_store.similarity_search, query, fetch_k
                )
                candidates = [d.page_content for d in docs]

                reranker = self._get_reranker()
                if reranker is not None and candidates:
                    pairs = [(query, text) for text in candidates]
                    scores_arr = await loop.run_in_executor(
                        None, reranker.predict, pairs
                    )
                    scores: list[float] = scores_arr.tolist()
                    ranked = sorted(
                        zip(scores, candidates),
                        key=lambda item: item[0],
                        reverse=True,
                    )
                    asyncio.create_task(self._track_access_counts(docs[:k]))
                    return [(text, score) for score, text in ranked[:k]]

            # Fallback: cosine similarity scores from Qdrant.
            scored_docs = await loop.run_in_executor(
                None, self.vector_store.similarity_search_with_score, query, k
            )
            asyncio.create_task(self._track_access_counts([doc for doc, _ in scored_docs]))
            return [(doc.page_content, float(score)) for doc, score in scored_docs]

        except Exception as exc:
            logger.warning("Qdrant scored search error: %s", exc)
            return []

    async def _track_access_counts(self, docs: list) -> None:
        """
        Track which memories were accessed for promotion logic.
        Updates access counts in the background.
        """
        try:
            for doc in docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    point_id = doc.metadata.get("id")
                    if point_id:
                        await self._increment_access_count(point_id)
        except Exception as exc:
            logger.debug("Access tracking failed: %s", exc)

    # ── Combined context ──────────────────────────────────────────────────────

    async def build_context_messages(
        self, session_id: str, current_query: str
    ) -> tuple[list[dict[str, str]], list[str]]:
        """
        Returns:
          history   — recent turns as OpenAI-style messages (injected before user turn)
          memories  — relevant long-term snippets (injected into system prompt)

        Both retrievals are fired concurrently with asyncio.gather so total
        latency is max(redis_ms, qdrant_ms) instead of their sum.
        """
        history, memories = await asyncio.gather(
            self.get_short_term(session_id),
            self.search_long_term(current_query),
        )
        return history, memories

    # ── LLM-based fact extraction (multilingual) ─────────────────────────────

    async def _extract_facts(self, text: str) -> Optional[list[dict[str, str]]]:
        """
        Extract structured facts from text using LLM for multilingual support.

        Returns a list of facts with type and value, or None if LLM is unavailable.
        Fact types: name, profession, location, preference, hobby, relation, other
        """
        if self._llm is None:
            return None

        prompt = f"""Extract personal facts from this text. Return a JSON list of facts.
Each fact should have: type (name|profession|location|preference|hobby|relation|other), value, and confidence (0-1).

Text: {text}

Return only JSON like: [{{"type": "name", "value": "Charlie", "confidence": 0.9}}]"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self._llm.chat_completions(
                messages,
                max_tokens=256,
                temperature=0.3,
            )
            if isinstance(response, dict):
                content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
                import json
                facts = json.loads(content)
                return facts
        except Exception as exc:
            logger.debug("Fact extraction failed: %s", exc)
        return None

    async def _async_fact_processing(
        self,
        text: str,
        session_id: str,
        was_forced: bool = False,
        base_importance: float = 0.5,
    ) -> None:
        """
        Background task for LLM-based fact extraction and contradiction detection.
        Runs asynchronously after store_exchange completes - doesn't block user response.

        Args:
            text: The combined user+assistant text
            session_id: Session identifier
            was_forced: True if already stored with force=True
            base_importance: Base importance from store_exchange (boosted for facts)
        """
        try:
            llm_facts = await self._extract_facts(text)
            if not llm_facts:
                return

            high_confidence_facts = [
                f for f in llm_facts
                if isinstance(f.get("confidence"), (int, float)) and float(f.get("confidence", 0)) >= 0.8
            ]
            if not high_confidence_facts:
                return

            importance = min(1.0, base_importance + 0.2)

            loop = asyncio.get_running_loop()
            embeddings = self._get_embeddings()
            vector = await loop.run_in_executor(None, embeddings.embed_query, text)

            contradiction = await self._find_contradictions(text, vector)
            if contradiction:
                logger.info(
                    "Updating via async fact processing: %s", contradiction["reason"]
                )
                await self._update_memory(
                    contradiction["point_id"], text, vector, session_id
                )
            elif not was_forced:
                logger.debug(
                    "Storing via async fact processing: %d facts (importance=%.1f)",
                    len(high_confidence_facts),
                    importance,
                )
                await self.add_to_long_term(
                    text, session_id, force=True, importance=importance
                )

        except Exception as exc:
            logger.debug("Async fact processing failed: %s", exc)

    async def _find_contradictions(
        self, text: str, vector: list[float]
    ) -> Optional[dict[str, Any]]:
        """
        Find existing memory that contradicts the new text.

        Uses semantic search to find similar memories, then checks if they
        contain conflicting information using the LLM.

        Returns dict with conflicting point_id and old_text if contradiction found.
        """
        if self._qdrant_async is None or self._llm is None:
            return None

        try:
            response = await self._qdrant_async.search(
                collection_name=_COLLECTION,
                query_vector=vector,
                limit=5,
                score_threshold=0.7,
            )

            for point in response.points:
                old_text = point.payload.get("page_content", "")
                if not old_text:
                    continue

                prompt = f"""Determine if these two texts contain contradictory information about the same person.

Text A: {old_text}
Text B: {text}

Return JSON: {{"contradicts": true/false, "reason": "brief explanation"}}"""

                messages = [{"role": "user", "content": prompt}]
                result = await self._llm.chat_completions(
                    messages,
                    max_tokens=128,
                    temperature=0.3,
                )

                if isinstance(result, dict):
                    content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    import json
                    try:
                        analysis = json.loads(content)
                        if analysis.get("contradicts"):
                            return {
                                "point_id": point.id,
                                "old_text": old_text,
                                "reason": analysis.get("reason", ""),
                            }
                    except json.JSONDecodeError:
                        continue

        except Exception as exc:
            logger.debug("Contradiction check failed: %s", exc)

        return None

    async def _update_memory(
        self, point_id: str, text: str, vector: list[float], session_id: str
    ) -> None:
        """
        Update an existing memory point with new text and vector.
        """
        try:
            await self._qdrant_async.upsert(
                collection_name=_COLLECTION,
                points=[
                    qdrant_models.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "page_content": text,
                            "metadata": {"session_id": session_id},
                        },
                    )
                ],
            )
            logger.info("Updated memory point %s", point_id)
        except Exception as exc:
            logger.warning("Failed to update memory: %s", exc)

    # ── Tool usage lessons (meta-learning) ────────────────────────────────────

    async def store_lesson(
        self,
        lesson_text: str,
        context: str,
        *,
        category: str = "tool_usage",
        ttl_days: int = 7,
    ) -> None:
        """
        Store a learned lesson about tool usage patterns with TTL.

        Args:
            lesson_text: The lesson/reminder text to remember
            context: When this lesson applies (searched semantically)
            category: Type of lesson (tool_usage, tool_mistake, etc.)
            ttl_days: Days until lesson expires (default 7 days)
        """
        if self._qdrant_async is None:
            return

        combined = f"Context: {context}\nLesson: {lesson_text}"
        ttl_seconds = ttl_days * 24 * 3600

        try:
            loop = asyncio.get_running_loop()
            embeddings = self._get_embeddings()
            vector = await loop.run_in_executor(
                None, embeddings.embed_query, combined
            )

            await self._qdrant_async.upsert(
                collection_name=_LESSONS_COLLECTION,
                points=[
                    qdrant_models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "page_content": combined,
                            "category": category,
                            "created_at": time.time(),
                            "ttl": ttl_seconds,
                        },
                    )
                ],
            )
            logger.info(
                "Stored lesson (TTL=%dd): %s", ttl_days, lesson_text[:100]
            )
        except Exception as exc:
            logger.warning("Failed to store lesson: %s", exc)

    async def get_relevant_lessons(self, query: str, k: int = 3) -> list[str]:
        """
        Retrieve relevant lessons for a given query.

        Args:
            query: Current user query
            k: Number of lessons to retrieve

        Returns:
            List of relevant lesson texts
        """
        if self._lessons_vector_store is None:
            return []
        try:
            loop = asyncio.get_running_loop()
            docs = await loop.run_in_executor(
                None,
                self._lessons_vector_store.similarity_search,
                query,
                k,
            )
            return [d.page_content for d in docs]
        except Exception as exc:
            logger.warning("Failed to retrieve lessons: %s", exc)
            return []

    async def evaluate_and_store_lesson(
        self,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        session_id: str,
    ) -> None:
        """
        Evaluate tool usage in a conversation and store lessons if needed.

        Looks for patterns like:
        - Model answered without using available tools
        - Model made up information when tools were available
        - Model chained tools correctly/incorrectly

        Args:
            messages: Full message history
            response: Final LLM response
            session_id: Session identifier
        """
        if self._llm is None:
            return

        try:
            has_tool_calls = any(
                m.get("tool_calls") for m in messages if m.get("role") == "assistant"
            )
            tool_results = [m for m in messages if m.get("role") == "tool"]

            if not has_tool_calls and not tool_results:
                return

            assistant_msgs = [
                m.get("content", "") or m.get("reasoning_content", "")
                for m in messages
                if m.get("role") == "assistant"
            ]
            user_query = next(
                (m.get("content", "") for m in messages if m.get("role") == "user"),
                "",
            )
            final_response = _extract_content(
                response.get("choices", [{}])[0].get("message", {})
            )

            prompt = f"""Analyze this conversation for tool usage patterns and generate lessons.

User query: {user_query}
Final response: {final_response}
Had tool calls: {has_tool_calls}
Tool results: {len(tool_results)}

Check for these issues:
1. Model made up facts when tools were available
2. Model answered without calling needed tools
3. Model failed to chain tools when needed
4. Model ignored tool results

Return JSON:
{{
    "has_issue": true/false,
    "lesson_type": "tool_mistake|tool_success|general_reminder",
    "lesson": "The reminder text to remember",
    "context": "When this lesson applies"
}}

If no issue found, return: {{"has_issue": false}}"""

            messages_for_llm = [{"role": "user", "content": prompt}]
            result = await self._llm.chat_completions(
                messages_for_llm,
                max_tokens=256,
                temperature=0.3,
            )

            if isinstance(result, dict):
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                import json
                analysis = json.loads(content)
                if analysis.get("has_issue"):
                    await self.store_lesson(
                        lesson_text=analysis.get("lesson", ""),
                        context=analysis.get("context", user_query),
                        category=analysis.get("lesson_type", "tool_usage"),
                    )

        except Exception as exc:
            logger.debug("Lesson evaluation failed: %s", exc)

    # ── Cleanup ───────────────────────────────────────────────────────────────

    async def close(self) -> None:
        await self.redis_client.aclose()
        await self._qdrant_async.close()
        self._qdrant_sync.close()

    # ── Insight Extraction (H-MEM Layer 3) ───────────────────────────────────

    async def _generate_insight(
        self, related_texts: list[str], context: str
    ) -> Optional[str]:
        """
        Generate a high-level insight by abstracting from related memories.
        This creates the third layer in the hierarchical memory system.
        """
        if self._llm is None or not related_texts:
            return None

        combined_texts = "\n\n".join(related_texts[:5])

        prompt = f"""Analyze these related memories and generate a high-level insight or pattern that summarizes them.

Related memories:
{combined_texts}

Context: {context}

Generate a concise insight (1-2 sentences) that captures the key pattern or learning.
Focus on: user preferences, recurring behaviors, important relationships, or valuable lessons.

Return JSON: {{"insight": "the insight text", "summary": "brief one-line summary"}}"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self._llm.chat_completions(
                messages,
                max_tokens=128,
                temperature=0.3,
            )
            if isinstance(response, dict):
                content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
                import json
                result = json.loads(content)
                return result.get("insight")
        except Exception as exc:
            logger.debug("Insight generation failed: %s", exc)
        return None

    async def store_insight(
        self,
        insight: str,
        summary: str,
        related_point_ids: list[str],
        context: str,
        ttl_days: int = 30,
    ) -> Optional[str]:
        """
        Store an abstracted insight in the insights collection.
        Links back to the source memories for traceability.
        """
        if self._qdrant_async is None:
            return None

        insight_id = str(uuid.uuid4())
        ttl_seconds = ttl_days * 24 * 3600

        try:
            loop = asyncio.get_running_loop()
            embeddings = self._get_embeddings()
            vector = await loop.run_in_executor(
                None, embeddings.embed_query, insight
            )

            await self._qdrant_async.upsert(
                collection_name=_INSIGHTS_COLLECTION,
                points=[
                    qdrant_models.PointStruct(
                        id=insight_id,
                        vector=vector,
                        payload={
                            "page_content": insight,
                            "summary": summary,
                            "context": context,
                            "related_point_ids": related_point_ids,
                            "layer": MemoryLayer.ABSTRACTED_INSIGHTS.value,
                            "created_at": time.time(),
                            "ttl": ttl_seconds,
                            "access_count": 0,
                            "last_accessed": time.time(),
                        },
                    )
                ],
            )
            logger.info("Stored insight (TTL=%dd): %s", ttl_days, summary[:50])
            return insight_id
        except Exception as exc:
            logger.warning("Failed to store insight: %s", exc)
            return None

    async def _extract_facts_for_insight(
        self, text: str
    ) -> Optional[list[dict[str, str]]]:
        """
        Extract facts specifically for insight generation.
        Different from _extract_facts - focuses on patterns and preferences.
        """
        if self._llm is None:
            return None

        prompt = f"""Extract factual statements that could form patterns across conversations.
Focus on: preferences, habits, important relationships, goals, constraints, and recurring needs.

Text: {text}

Return JSON list: [{{"type": "preference|habit|relationship|goal|constraint|other", "value": "the fact", "confidence": 0.0-1.0}}]"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self._llm.chat_completions(
                messages,
                max_tokens=256,
                temperature=0.3,
            )
            if isinstance(response, dict):
                content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
                import json
                facts = json.loads(content)
                return facts
        except Exception as exc:
            logger.debug("Fact extraction for insight failed: %s", exc)
        return None

    # ── Access Tracking & Memory Promotion ──────────────────────────────────

    async def _increment_access_count(self, point_id: str) -> Optional[dict]:
        """Increment access count and return updated metadata if promotion is needed."""
        if self._qdrant_async is None:
            return None

        try:
            response = await self._qdrant_async.retrieve(
                collection_name=_COLLECTION,
                ids=[point_id],
            )
            if not response:
                return None

            point = response[0]
            payload = point.payload or {}
            access_count = payload.get("access_count", 0) + 1
            last_accessed = time.time()

            needs_promotion = access_count >= ACCESS_COUNT_PROMOTE_THRESHOLD

            await self._qdrant_async.set_payload(
                collection_name=_COLLECTION,
                payload={
                    "access_count": access_count,
                    "last_accessed": last_accessed,
                },
                points=[point_id],
            )

            if needs_promotion and payload.get("layer") != MemoryLayer.EXTRACTED_FACTS.value:
                return {
                    "point_id": point_id,
                    "access_count": access_count,
                    "page_content": payload.get("page_content", ""),
                }
            return None

        except Exception as exc:
            logger.debug("Access count update failed: %s", exc)
            return None

    async def _promote_to_insight(
        self, memory_point: dict, related_memories: list[dict]
    ) -> None:
        """
        Promote frequently-accessed memories to the insight layer.
        Generates a high-level abstraction from related memories.
        """
        if not related_memories:
            return

        related_texts = [
            m.get("payload", {}).get("page_content", "")
            for m in related_memories
            if m.get("payload", {}).get("page_content")
        ]
        related_ids = [m["id"] for m in related_memories]

        context = memory_point.get("page_content", "")[:200]
        insight = await self._generate_insight(related_texts, context)

        if insight:
            await self.store_insight(
                insight=insight,
                summary=insight[:100],
                related_point_ids=related_ids,
                context=context,
                ttl_days=90,
            )

    async def promote_memories_if_needed(self) -> int:
        """
        Background task to promote frequently-accessed memories to insights.
        Returns the number of memories promoted.
        """
        if self._qdrant_async is None:
            return 0

        promoted_count = 0
        try:
            response = await self._qdrant_async.scroll(
                collection_name=_COLLECTION,
                scroll_filter=None,
                limit=100,
                with_payload=True,
            )

            for point in response.points:
                payload = point.payload or {}
                access_count = payload.get("access_count", 0)

                if access_count >= ACCESS_COUNT_PROMOTE_THRESHOLD:
                    layer = payload.get("layer", MemoryLayer.RAW_EXCHANGE.value)
                    if layer != MemoryLayer.EXTRACTED_FACTS.value:
                        similar_response = await self._qdrant_async.search(
                            collection_name=_COLLECTION,
                            query_vector=point.vector,
                            limit=5,
                            score_threshold=0.7,
                        )
                        related = [
                            {"id": p.id, "payload": p.payload}
                            for p in similar_response.points
                            if p.id != point.id
                        ]

                        await self._promote_to_insight(
                            {"id": point.id, "page_content": payload.get("page_content", "")},
                            related,
                        )

                        await self._qdrant_async.set_payload(
                            collection_name=_COLLECTION,
                            payload={"layer": MemoryLayer.EXTRACTED_FACTS.value},
                            points=[point.id],
                        )
                        promoted_count += 1

            if promoted_count > 0:
                logger.info("Promoted %d memories to insights", promoted_count)

        except Exception as exc:
            logger.warning("Memory promotion task failed: %s", exc)

        return promoted_count

    # ── Query Complexity-based Routing ───────────────────────────────────────

    def _estimate_query_complexity(self, query: str) -> str:
        """
        Estimate query complexity to route to appropriate memory layer.
        Returns 'simple', 'moderate', or 'complex'.
        """
        query_lower = query.lower()
        complex_count = sum(1 for kw in COMPLEXITY_KEYWORDS if kw in query_lower)
        simple_count = sum(1 for kw in SIMPLE_FACTUAL_KEYWORDS if kw in query_lower)

        word_count = len(query.split())

        if complex_count >= 2 or word_count >= 15:
            return "complex"
        elif simple_count >= 1 and complex_count == 0:
            return "simple"
        else:
            return "moderate"

    async def _search_insights(self, query: str, k: int) -> list[Document]:
        """Search the insights layer directly and return docs with metadata."""
        if self._insights_vector_store is None:
            return []

        try:
            loop = asyncio.get_running_loop()
            docs = await loop.run_in_executor(
                None, self._insights_vector_store.similarity_search, query, k
            )

            point_ids = []
            for doc in docs:
                if hasattr(doc, "metadata") and doc.metadata:
                    point_id = doc.metadata.get("id")
                    if point_id:
                        point_ids.append(point_id)

            if point_ids and self._qdrant_async:
                await self._qdrant_async.set_payload(
                    collection_name=_INSIGHTS_COLLECTION,
                    payload={"last_accessed": time.time()},
                    points=point_ids,
                )

            return docs
        except Exception as exc:
            logger.debug("Insight search failed: %s", exc)
            return []

    async def _get_related_memories(self, insight_id: str) -> list[str]:
        """Get the original memories that formed an insight."""
        if self._qdrant_async is None:
            return []

        try:
            response = await self._qdrant_async.retrieve(
                collection_name=_INSIGHTS_COLLECTION,
                ids=[insight_id],
            )
            if response:
                related_ids = response[0].payload.get("related_point_ids", [])
                if related_ids:
                    memories_response = await self._qdrant_async.retrieve(
                        collection_name=_COLLECTION,
                        ids=related_ids[:5],
                    )
                    return [
                        p.payload.get("page_content", "")
                        for p in memories_response
                        if p.payload.get("page_content")
                    ]
        except Exception as exc:
            logger.debug("Related memory retrieval failed: %s", exc)
        return []

    async def adaptive_search(
        self, query: str, k: int = 3
    ) -> tuple[list[str], list[str]]:
        """
        Route query to appropriate memory layer based on complexity.
        
        Returns:
            (insights, memories) - insights from Layer 3, memories from Layer 1/2
            The insights are more abstract summaries, memories are concrete facts.
        """
        complexity = self._estimate_query_complexity(query)
        insight_docs: list[Document] = []
        memories: list[str] = []

        if complexity == "complex":
            insight_docs = await self._search_insights(query, k)
            if insight_docs:
                first_doc = insight_docs[0]
                insight_id = getattr(first_doc, "metadata", {}).get("id") if hasattr(first_doc, "metadata") else None
                related = await self._get_related_memories(insight_id or "")
                memories = related[:k]
            else:
                memories = await self.search_long_term(query, k)

        elif complexity == "moderate":
            insight_docs = await self._search_insights(query, min(2, k))
            memories = await self.search_long_term(query, max(1, k - len(insight_docs)))

        else:
            memories = await self.search_long_term(query, k)

        insights = [getattr(d, "page_content", str(d)) for d in insight_docs]

        logger.debug(
            "adaptive_search: complexity=%s, insights=%d, memories=%d",
            complexity,
            len(insights),
            len(memories),
        )
        return insights, memories

    # ── Dynamic TTL Adjustment ───────────────────────────────────────────────

    async def adjust_ttl_based_on_usage(self) -> int:
        """
        Adjust TTL for memories based on access patterns.
        Frequently accessed memories get extended TTL.
        Returns count of memories with adjusted TTL.
        """
        if self._qdrant_async is None:
            return 0

        adjusted_count = 0
        try:
            response = await self._qdrant_async.scroll(
                collection_name=_COLLECTION,
                scroll_filter=None,
                limit=200,
                with_payload=True,
            )

            current_time = time.time()
            for point in response.points:
                payload = point.payload or {}
                access_count = payload.get("access_count", 0)
                last_accessed = payload.get("last_accessed", 0)
                current_ttl = payload.get("ttl", 0)

                days_since_access = (current_time - last_accessed) / 86400

                new_ttl = current_ttl
                ttl_days = current_ttl / 86400

                if access_count >= ACCESS_COUNT_TTL_EXTEND_THRESHOLD:
                    new_ttl = min(current_ttl * 1.5, 90 * 86400)
                    logger.debug(
                        "Extended TTL for %s: %dd -> %dd (access_count=%d)",
                        point.id,
                        ttl_days,
                        new_ttl / 86400,
                        access_count,
                    )
                elif days_since_access > DAYS_UNTIL_ACCESS_TRACK_RESET and access_count > 0:
                    new_ttl = max(current_ttl * 0.5, 1 * 86400)
                    logger.debug(
                        "Reduced TTL for %s: %dd -> %dd (unused for %dd)",
                        point.id,
                        ttl_days,
                        new_ttl / 86400,
                        days_since_access,
                    )

                if new_ttl != current_ttl:
                    await self._qdrant_async.set_payload(
                        collection_name=_COLLECTION,
                        payload={
                            "ttl": new_ttl,
                            "access_count": 0,
                        },
                        points=[point.id],
                    )
                    adjusted_count += 1

            if adjusted_count > 0:
                logger.info("Adjusted TTL for %d memories", adjusted_count)

        except Exception as exc:
            logger.warning("TTL adjustment failed: %s", exc)

        return adjusted_count

    # ── Memory Consolidation ────────────────────────────────────────────────

    async def consolidate_memories(self) -> dict:
        """
        Periodic consolidation task that:
        1. Promotes frequently-accessed memories to insights
        2. Adjusts TTLs based on usage
        3. Cleans up orphaned/expired references
        
        Returns consolidation stats.
        """
        stats = {
            "promoted": 0,
            "ttl_adjusted": 0,
            "started_at": time.time(),
        }

        stats["promoted"] = await self.promote_memories_if_needed()
        stats["ttl_adjusted"] = await self.adjust_ttl_based_on_usage()
        stats["duration_seconds"] = time.time() - stats["started_at"]

        logger.info(
            "Memory consolidation complete: promoted=%d, ttl_adjusted=%d, duration=%.1fs",
            stats["promoted"],
            stats["ttl_adjusted"],
            stats["duration_seconds"],
        )
        return stats

    # ── Background Consolidation Scheduler ──────────────────────────────────

    _consolidation_task: Optional[asyncio.Task] = None
    _consolidation_interval: int = 3600

    async def start_consolidation_scheduler(self, interval_seconds: int = 3600) -> None:
        """
        Start background task that runs consolidation periodically.
        """
        self._consolidation_interval = interval_seconds

        async def _run_periodic():
            while True:
                try:
                    await asyncio.sleep(self._consolidation_interval)
                    await self.consolidate_memories()
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("Periodic consolidation error: %s", exc)

        self._consolidation_task = asyncio.create_task(_run_periodic())
        logger.info(
            "Consolidation scheduler started (interval=%ds)",
            self._consolidation_interval,
        )

    async def stop_consolidation_scheduler(self) -> None:
        """Stop the background consolidation task."""
        if self._consolidation_task:
            self._consolidation_task.cancel()
            try:
                await self._consolidation_task
            except asyncio.CancelledError:
                pass
            self._consolidation_task = None
            logger.info("Consolidation scheduler stopped")


def _extract_content(message: dict[str, Any]) -> str:
    """Extract content from a message, falling back to reasoning_content."""
    content = (message.get("content") or "").strip()
    if content:
        return content
    return (message.get("reasoning_content") or "").strip()
