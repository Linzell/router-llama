"""
router-llama / models/memory.py
Two-tier conversation memory with Hippo-inspired lifecycle management:
  Short-term : Redis list  — recent turns per session, capped at max_history
  Long-term  : Qdrant      — semantic vector store with real decay + TTL enforcement

Memory lifecycle (inspired by hippocampal memory):
──────────────────────────────────────────────────
Every memory has a *strength* (0.0-1.0) and a *half_life* (in days).
Strength decays exponentially over time:

    strength = initial_strength × 2^(−elapsed_days / half_life)

Retrieval strengthens memories (reconsolidation):
  - Each recall extends half_life by RETRIEVAL_HALF_LIFE_BOOST days
  - Memories that are never recalled fade and are eventually pruned

TTL enforcement:
  - consolidate_memories() runs periodically and deletes memories whose
    strength has decayed below DECAY_PRUNE_THRESHOLD.
  - Memories tagged as errors get 2× half-life (hard lessons stick).
  - Explicitly stored facts get higher initial strength.

Storage strategy (organic — no keyword gate):
  1. Every substantive exchange (above MIN_STORE_CHARS) is a candidate.
  2. Near-duplicates (cosine >= DEDUP_THRESHOLD) are skipped.
  3. Contradictions are checked at a LOWER threshold (CONTRADICTION_THRESHOLD)
     — similar topic but potentially conflicting content.
  4. Explicit flags ("remember", "save", "note that") bypass dedup.

Reranker (CPU cross-encoder):
  Two-stage retrieval: bi-encoder ANN → cross-encoder rerank.
  Lazy-loaded, degrades gracefully if unavailable.

Performance:
  • redis.asyncio — non-blocking Redis I/O
  • AsyncQdrantClient — non-blocking Qdrant I/O
  • Single embedding pass per write
  • asyncio.gather for concurrent retrieval
  • ThreadPoolExecutor for CPU-bound work (embedding, reranking)
"""

from __future__ import annotations

import asyncio
import logging
import math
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

# Minimum combined character length before we consider storing.
MIN_STORE_CHARS: int = 50

# Cosine similarity threshold for deduplication (near-identical content).
DEDUP_THRESHOLD: float = 0.95

# Cosine threshold for contradiction detection (same topic, different facts).
# Lower than dedup — we want to catch "similar topic but conflicting info".
CONTRADICTION_THRESHOLD: float = 0.75

# ── Admission control ────────────────────────────────────────────────────────
# Minimum importance score for a memory to be admitted to long-term storage.
# Memories below this threshold are trivial (greetings, small talk) and not
# worth the storage + retrieval cost.
ADMISSION_MIN_IMPORTANCE: float = 0.15

# Maximum ratio of the most frequent character to total alphanumeric chars.
# Detects repetitive/junk content like "aaaaaaa" or "hahahahaha".
ADMISSION_MAX_CHAR_REPETITION: float = 0.5

# Minimum ratio of alphanumeric characters to total characters.
# Filters out content that is mostly punctuation/whitespace/noise.
ADMISSION_MIN_ALNUM_RATIO: float = 0.3

# Keywords that bypass the dedup check — explicit user intent wins.
_EXPLICIT_STORE_KEYWORDS: tuple[str, ...] = (
    "remember", "save", "note that", "retiens", "sauvegarde", "note que",
    "souviens", "n'oublie pas", "rappelle", "mémorise",
)

# ── Decay / half-life tunables (Hippo-inspired) ──────────────────────────────

# Default half-life in days for normal memories.
DEFAULT_HALF_LIFE_DAYS: float = 7.0

# Error-tagged memories get this multiplier on half-life.
ERROR_HALF_LIFE_MULTIPLIER: float = 2.0

# Explicit "remember" commands get this multiplier on half-life.
EXPLICIT_HALF_LIFE_MULTIPLIER: float = 3.0

# Each retrieval extends half_life by this many days.
RETRIEVAL_HALF_LIFE_BOOST: float = 2.0

# Memories whose strength decays below this are pruned during consolidation.
DECAY_PRUNE_THRESHOLD: float = 0.05

# Initial strength for new memories.
INITIAL_STRENGTH: float = 1.0


def _compute_strength(
    initial_strength: float, created_at: float, half_life_days: float,
    last_accessed: float = 0.0, access_count: int = 0,
) -> float:
    """
    Compute current memory strength using ACT-R–inspired activation.

    The model combines frequency (access_count) and recency (time since
    last access) inspired by Anderson's ACT-R cognitive architecture:

        base_activation = ln(n × t^(−d))

    where n = max(1, access_count), t = elapsed days since last access,
    d ≈ 0.5 (decay exponent).  The raw activation is then normalised to
    [0, initial_strength] using the sigmoid function and scaled by the
    half-life so that important memories (larger half_life) retain more
    strength.

    This replaces the simpler ``initial_strength × 2^(−t / half_life)``
    with a model that rewards memories accessed frequently AND recently.

    Falls back gracefully when access_count == 0 (new memories).
    """
    if half_life_days <= 0:
        return 0.0

    reference_time = max(created_at, last_accessed) if last_accessed else created_at
    elapsed_days = (time.time() - reference_time) / 86400.0
    if elapsed_days <= 0:
        return initial_strength

    # ACT-R decay exponent (Anderson & Schooler, 1991)
    _ACT_R_DECAY = 0.5

    n = max(1, access_count)
    # Base-level activation: ln(n * t^(-d))
    #   = ln(n) + (-d) * ln(t)
    #   = ln(n) - d * ln(t)
    activation = math.log(n) - _ACT_R_DECAY * math.log(max(elapsed_days, 0.001))

    # Normalise activation to [0, 1] via sigmoid, then scale.
    # The half_life_days acts as a temperature — longer half-life
    # ≈ more important memory ≈ slower effective decay.
    # We scale the activation by (7 / half_life_days) so that a 7-day
    # half-life gives the "neutral" mapping, shorter half-lives make
    # the sigmoid steeper (faster decay), longer ones make it shallower.
    temperature = half_life_days / 7.0
    sigmoid = 1.0 / (1.0 + math.exp(-activation / max(temperature, 0.01)))

    return initial_strength * sigmoid


def _passes_admission_control(text: str, importance: float, force: bool = False) -> bool:
    """
    Lightweight admission gate — reject low-quality content before embedding.

    Checks:
      1. Importance threshold (skip trivial exchanges).
      2. Alphanumeric ratio (reject noise/punctuation-heavy content).
      3. Character repetition (reject "aaaa", "hahaha" type content).

    Returns True if the memory should be admitted, False to reject.
    Forced stores (explicit "remember" commands) bypass all checks.
    """
    if force:
        return True

    if importance < ADMISSION_MIN_IMPORTANCE:
        logger.debug(
            "Admission rejected: importance %.2f < %.2f",
            importance, ADMISSION_MIN_IMPORTANCE,
        )
        return False

    if not text:
        return False

    total_chars = len(text)
    alnum_chars = sum(1 for c in text if c.isalnum())

    # Alphanumeric ratio check
    if total_chars > 0 and (alnum_chars / total_chars) < ADMISSION_MIN_ALNUM_RATIO:
        logger.debug(
            "Admission rejected: alnum ratio %.2f < %.2f",
            alnum_chars / total_chars, ADMISSION_MIN_ALNUM_RATIO,
        )
        return False

    # Character repetition check (only on alphanumeric chars)
    if alnum_chars > 10:
        from collections import Counter
        char_counts = Counter(c.lower() for c in text if c.isalnum())
        most_common_count = char_counts.most_common(1)[0][1]
        if (most_common_count / alnum_chars) > ADMISSION_MAX_CHAR_REPETITION:
            logger.debug(
                "Admission rejected: char repetition %.2f > %.2f",
                most_common_count / alnum_chars, ADMISSION_MAX_CHAR_REPETITION,
            )
            return False

    return True


def _importance_to_half_life(importance: float, is_error: bool = False, is_explicit: bool = False) -> float:
    """
    Convert importance score to a half-life in days.

    Scale:
      0.0-0.3 → 3 days   (trivial/greetings)
      0.3-0.5 → 7 days   (normal conversation)
      0.5-0.7 → 14 days  (important facts)
      0.7-0.9 → 30 days  (critical personal info)
      0.9-1.0 → 60 days  (extremely high value)

    Multiplied by ERROR_HALF_LIFE_MULTIPLIER for errors,
    EXPLICIT_HALF_LIFE_MULTIPLIER for explicit stores.
    """
    if importance < 0.3:
        base = 3.0
    elif importance < 0.5:
        base = 7.0
    elif importance < 0.7:
        base = 14.0
    elif importance < 0.9:
        base = 30.0
    else:
        base = 60.0

    if is_error:
        base *= ERROR_HALF_LIFE_MULTIPLIER
    if is_explicit:
        base *= EXPLICIT_HALF_LIFE_MULTIPLIER

    return base


def _calculate_importance(
    user_content: str,
    assistant_content: str,
    explicit: bool,
) -> float:
    """
    Calculate importance score (0.0-1.0) for memory half-life.

    Language-agnostic factors:
      - Explicit store keywords → 0.85
      - Content length (longer = more substantive)
      - Question complexity (multiple sentences, code blocks)
      - Information density (numbers, names, URLs)
    """
    if explicit:
        return 0.85

    importance = 0.3  # baseline for any stored exchange

    combined = user_content + assistant_content
    length = len(combined)

    # Length factor: longer exchanges tend to contain more substance.
    # 0 chars → 0.0, 500+ chars → 0.15
    length_score = min(0.15, length / 3500.0)
    importance += length_score

    # Information density: numbers, URLs, code patterns, emails
    # These are language-agnostic signals of factual content.
    density_signals = [
        bool(re.search(r'\d{2,}', combined)),            # numbers (2+ digits)
        bool(re.search(r'https?://', combined)),          # URLs
        bool(re.search(r'```', combined)),                # code blocks
        bool(re.search(r'[\w.+-]+@[\w-]+\.[\w.]+', combined)),  # emails
        bool(re.search(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)+', combined)),  # proper names (capitalized words)
    ]
    density_score = sum(density_signals) * 0.05
    importance += min(0.2, density_score)

    # Multi-turn complexity: if assistant response is substantial, content is richer
    if len(assistant_content) > 300:
        importance += 0.1

    # User asked a real question (ends with ?)
    if user_content.strip().endswith("?"):
        importance += 0.05

    return min(1.0, importance)


# Collection names in Qdrant.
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

# Query complexity patterns
COMPLEXITY_KEYWORDS = [
    "why", "how", "explain", "think", "consider", "analyze",
    "compare", "difference", "should", "would", "could",
    "remember", "previous", "past", "before", "when", "where",
    # French equivalents
    "pourquoi", "comment", "expliquer", "penser", "considérer",
    "analyser", "comparer", "différence", "devrait", "avant",
]
SIMPLE_FACTUAL_KEYWORDS = [
    "what", "who", "name", "phone", "email", "address", "date", "time",
    # French equivalents
    "quoi", "qui", "nom", "téléphone", "adresse", "heure",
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

RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_FETCH_MULTIPLIER: int = 4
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
        # Async QdrantClient — used for all direct Qdrant operations.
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
        self._reranker: Optional[CrossEncoder] = None
        self._reranker_unavailable: bool = False
        self._llm = llm
        self._consolidation_task: Optional[asyncio.Task] = None
        self._consolidation_interval: int = 3600

    # ── Init ──────────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Connect to Redis + Qdrant, migrate legacy data, create collections."""
        await self.redis_client.ping()

        embeddings = self._get_embeddings()
        vector_dim = self._vector_dim(embeddings)

        # ── One-time migration: wipe legacy collections ──────────────────
        # Old memories lack decay metadata (half_life_days, strength, etc.)
        # and contain duplicates from the double-store bug.  Detect legacy
        # data by sampling one point: if it's missing `half_life_days` the
        # entire collection is old-schema.  Recreate from scratch.
        await self._migrate_legacy_collections(vector_dim)

        for collection_name in (_COLLECTION, _LESSONS_COLLECTION, _INSIGHTS_COLLECTION):
            if not await self._qdrant_async.collection_exists(collection_name):
                await self._qdrant_async.create_collection(
                    collection_name=collection_name,
                    vectors_config=qdrant_models.VectorParams(
                        size=vector_dim,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                    timeout=60,
                )

        # Ensure payload indexes for filter queries (idempotent).
        await self._ensure_payload_indexes()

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

    async def _migrate_legacy_collections(self, vector_dim: int) -> None:
        """
        One-time migration: detect old-schema collections and recreate them.

        Detection: sample one point from llama_memories — if it exists but
        lacks the `half_life_days` field, it's legacy data.  Drop and
        recreate all three collections so the new decay system starts clean.

        This runs ONCE (first deploy after the rewrite).  On subsequent
        starts, the sampled point will have `half_life_days` and the
        migration is a no-op.
        """
        try:
            if not await self._qdrant_async.collection_exists(_COLLECTION):
                return  # nothing to migrate

            # Sample one point
            response = await self._qdrant_async.scroll(
                collection_name=_COLLECTION,
                limit=1,
                with_payload=True,
            )
            points = response[0] if isinstance(response, tuple) else response.points
            if not points:
                return  # empty collection, nothing to do

            sample_payload = points[0].payload or {}
            if "half_life_days" in sample_payload:
                return  # already new schema, skip migration

            # ── Legacy data detected — wipe and recreate ──
            for name in (_COLLECTION, _LESSONS_COLLECTION, _INSIGHTS_COLLECTION):
                if await self._qdrant_async.collection_exists(name):
                    info = await self._qdrant_async.get_collection(name)
                    old_count = info.points_count
                    await self._qdrant_async.delete_collection(name)
                    logger.warning(
                        "MIGRATION: wiped legacy collection '%s' (%d points, "
                        "missing decay metadata)",
                        name, old_count,
                    )

                await self._qdrant_async.create_collection(
                    collection_name=name,
                    vectors_config=qdrant_models.VectorParams(
                        size=vector_dim,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                    timeout=60,
                )

            logger.warning(
                "MIGRATION COMPLETE: all memory collections recreated with "
                "new decay schema.  Memories will rebuild naturally from "
                "new conversations."
            )

        except Exception as exc:
            logger.error("Legacy migration check failed: %s", exc)

    async def _ensure_payload_indexes(self) -> None:
        """Create payload indexes on memory collections for filter performance.

        Index creation is idempotent — Qdrant silently ignores requests to
        create indexes that already exist.
        """
        indexes = [
            ("created_at", qdrant_models.PayloadSchemaType.FLOAT),
            ("half_life_days", qdrant_models.PayloadSchemaType.FLOAT),
            ("metadata.session_id", qdrant_models.PayloadSchemaType.KEYWORD),
        ]
        for collection_name in (_COLLECTION, _LESSONS_COLLECTION, _INSIGHTS_COLLECTION):
            for field, schema_type in indexes:
                try:
                    await self._qdrant_async.create_payload_index(
                        collection_name=collection_name,
                        field_name=field,
                        field_schema=schema_type,
                    )
                except Exception:
                    pass  # Index already exists or collection missing
        logger.info("Payload indexes ensured on memory collections")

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
        """Lazy-load CPU cross-encoder reranker. Returns None on failure."""
        if self._reranker is not None:
            return self._reranker
        if self._reranker_unavailable:
            return None
        try:
            self._reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
            logger.info("Reranker loaded: %s", RERANKER_MODEL)
            return self._reranker
        except Exception as exc:
            logger.warning("Reranker unavailable (%s): %s", RERANKER_MODEL, exc)
            self._reranker_unavailable = True
            return None

    async def _rerank(self, query: str, texts: list[str], k: int) -> list[str]:
        """Rerank texts by cross-encoder relevance, return top-k."""
        reranker = self._get_reranker()
        if reranker is None or not texts:
            return texts[:k]
        try:
            loop = asyncio.get_running_loop()
            pairs = [(query, text) for text in texts]
            scores_arr = await loop.run_in_executor(None, reranker.predict, pairs)
            scores: list[float] = scores_arr.tolist()
            ranked = sorted(zip(scores, texts), key=lambda x: x[0], reverse=True)
            return [text for _, text in ranked[:k]]
        except Exception as exc:
            logger.warning("Reranking failed, falling back to bi-encoder: %s", exc)
            return texts[:k]

    # ── Short-term memory (Redis) ─────────────────────────────────────────────

    async def add_to_short_term(
        self, session_id: str, user_msg: str, assistant_msg: str
    ) -> None:
        """Prepend a turn to the Redis list for this session."""
        key = f"conversation:{session_id}"
        await self.redis_client.lpush(key, f"{user_msg}|||{assistant_msg}")
        await self.redis_client.ltrim(key, 0, self.max_history - 1)

    async def get_short_term(
        self, session_id: str, max_turns: int = 10
    ) -> list[dict[str, str]]:
        """Return recent history as OpenAI-style messages, oldest-first."""
        raw = await self.redis_client.lrange(f"conversation:{session_id}", 0, -1)
        messages: list[dict[str, str]] = []
        for entry in reversed(raw):
            parts = entry.split("|||", 1)
            if len(parts) == 2:
                messages.append({"role": "user", "content": parts[0]})
                messages.append({"role": "assistant", "content": parts[1]})
                if len(messages) >= max_turns * 2:
                    break
        return messages

    async def clear_short_term(self, session_id: str) -> None:
        await self.redis_client.delete(f"conversation:{session_id}")

    # ── Long-term memory (Qdrant) — dedup & contradiction ─────────────────────

    async def _embed_text(self, text: str) -> Optional[list[float]]:
        """Embed text in executor. Returns None on failure."""
        try:
            loop = asyncio.get_running_loop()
            embeddings = self._get_embeddings()
            return await loop.run_in_executor(None, embeddings.embed_query, text)
        except Exception as exc:
            logger.warning("Embedding failed: %s", exc)
            return None

    async def _is_duplicate(
        self, text: str, vector: Optional[list[float]] = None
    ) -> bool:
        """
        Return True when a near-identical point already exists in Qdrant.
        Uses DEDUP_THRESHOLD (0.95) — only catches near-duplicates.
        """
        if self.vector_store is None:
            return False
        try:
            if vector is None:
                vector = await self._embed_text(text)
                if vector is None:
                    return False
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

    async def _find_contradictions(
        self, text: str, vector: list[float]
    ) -> Optional[dict[str, Any]]:
        """
        Find existing memory that contradicts the new text.

        Uses CONTRADICTION_THRESHOLD (0.75) — catches same-topic content
        that may contain conflicting information.

        Only runs LLM check if an LLM is available; otherwise skips.
        """
        if self._qdrant_async is None or self._llm is None:
            return None

        try:
            response = await self._qdrant_async.query_points(
                collection_name=_COLLECTION,
                query=vector,
                limit=3,
                score_threshold=CONTRADICTION_THRESHOLD,
            )

            for point in response.points:
                old_text = point.payload.get("page_content", "")
                if not old_text:
                    continue

                # Skip if it's a near-duplicate (handled by dedup)
                # We only want contradiction checks on similar-but-different content
                if hasattr(point, "score") and point.score >= DEDUP_THRESHOLD:
                    continue

                prompt = f"""Determine if these two texts contain contradictory information about the same topic or person.

Text A (existing memory): {old_text[:500]}
Text B (new information): {text[:500]}

Return JSON: {{"contradicts": true/false, "reason": "brief explanation"}}
Only return true if they genuinely conflict (e.g. different values for the same fact)."""

                messages = [{"role": "user", "content": prompt}]
                result = await self._llm.chat_completions(
                    messages, max_tokens=128, temperature=0.1,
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
        """Update an existing memory point (contradiction resolution)."""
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
                            "layer": MemoryLayer.RAW_EXCHANGE.value,
                            "strength": INITIAL_STRENGTH,
                            "half_life_days": DEFAULT_HALF_LIFE_DAYS,
                            "created_at": time.time(),
                            "last_accessed": 0.0,
                            "access_count": 0,
                            "updated_at": time.time(),
                        },
                    )
                ],
            )
            logger.info("Updated contradictory memory %s", point_id)
        except Exception as exc:
            logger.warning("Failed to update memory: %s", exc)

    # ── Long-term memory — storage ────────────────────────────────────────────

    async def add_to_long_term(
        self,
        text: str,
        session_id: str,
        *,
        force: bool = False,
        importance: float = 0.5,
        is_error: bool = False,
        is_explicit: bool = False,
    ) -> None:
        """
        Store a text snippet as a vector in Qdrant with decay metadata.

        Each memory gets:
          - strength: initial strength (1.0)
          - half_life_days: computed from importance + error/explicit flags
          - created_at: timestamp for decay calculation
          - last_accessed: updated on retrieval (resets decay clock)
          - access_count: for promotion logic
          - layer: RAW_EXCHANGE initially
        """
        if self.vector_store is None:
            return

        # Admission control — reject low-quality content before embedding.
        if not _passes_admission_control(text, importance, force=force):
            return

        half_life = _importance_to_half_life(importance, is_error=is_error, is_explicit=is_explicit)

        vector = await self._embed_text(text)
        if vector is None:
            return

        # Step 1: Check for near-duplicates
        if not force and await self._is_duplicate(text, vector=vector):
            logger.debug(
                "Skipping duplicate memory (similarity >= %.2f)", DEDUP_THRESHOLD
            )
            return

        # Step 2: Check for contradictions (separate, lower threshold)
        # Only if we have an LLM and this isn't a forced write
        if not force and self._llm:
            contradiction = await self._find_contradictions(text, vector)
            if contradiction:
                logger.info(
                    "Updating contradictory memory: %s → %s",
                    contradiction["old_text"][:50],
                    text[:50],
                )
                await self._update_memory(
                    contradiction["point_id"], text, vector, session_id
                )
                return

        # Step 3: Store new memory with full decay metadata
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
                            "layer": MemoryLayer.RAW_EXCHANGE.value,
                            "strength": INITIAL_STRENGTH,
                            "half_life_days": half_life,
                            "importance": importance,
                            "created_at": time.time(),
                            "last_accessed": 0.0,
                            "access_count": 0,
                        },
                    )
                ],
            )
            logger.debug(
                "Stored memory (half_life=%.0fd, importance=%.2f, %d chars)",
                half_life, importance, len(text),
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

        1. Skip if combined text is too short.
        2. Calculate importance (language-agnostic).
        3. Store with importance-based half-life.
        4. Fire-and-forget fact extraction (if LLM available) — does NOT
           re-store the same text; only extracts and stores individual facts.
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
            combined, session_id, force=explicit,
            importance=importance, is_explicit=explicit,
        )

        # Background fact extraction — extracts INDIVIDUAL facts, not the whole text
        if self._llm:
            asyncio.create_task(
                self._async_fact_processing(user_content, assistant_content, session_id, importance)
            )

    # ── Long-term memory — retrieval with strength-weighted scoring ───────────

    async def search_long_term(self, query: str, k: int = 3) -> list[str]:
        """
        Return the k most relevant stored snippets for *query*.

        Two-stage retrieval + strength weighting:
          1. Bi-encoder ANN (Qdrant) → fetch candidates
          2. Cross-encoder rerank → score by relevance
          3. Boost scores by current memory strength (decayed)
          4. Track access on returned memories (extends half-life)

        Applies a minimum relevance threshold so irrelevant/stale memories
        from unrelated past conversations are NOT injected into context.
        """
        if self.vector_store is None:
            return []
        t0 = time.perf_counter()
        try:
            loop = asyncio.get_running_loop()
            if RERANKER_ENABLED:
                fetch_k = k * RERANKER_FETCH_MULTIPLIER
                docs_and_scores = await loop.run_in_executor(
                    None, self.vector_store.similarity_search_with_score, query, fetch_k
                )
                # Filter by minimum similarity score BEFORE reranking.
                # This prevents injecting completely irrelevant memories that
                # happen to be the "closest" in a sparse vector space.
                MIN_SIMILARITY_SCORE = 0.35
                filtered = [
                    (doc, score) for doc, score in docs_and_scores
                    if score >= MIN_SIMILARITY_SCORE
                ]
                if not filtered:
                    logger.debug(
                        "search_long_term: all %d candidates below threshold %.2f",
                        len(docs_and_scores), MIN_SIMILARITY_SCORE,
                    )
                    return []
                docs = [doc for doc, _ in filtered]
                candidates = [d.page_content for d in docs]
                results = await self._rerank(query, candidates, k)
            else:
                docs_and_scores = await loop.run_in_executor(
                    None, self.vector_store.similarity_search_with_score, query, k
                )
                MIN_SIMILARITY_SCORE = 0.35
                filtered = [
                    (doc, score) for doc, score in docs_and_scores
                    if score >= MIN_SIMILARITY_SCORE
                ]
                docs = [doc for doc, _ in filtered]
                results = [d.page_content for d in docs]

            # Track access on returned docs to strengthen memories
            asyncio.create_task(self._strengthen_on_retrieval(docs[:k]))

            logger.debug(
                "search_long_term: %.0fms → %d results (filtered from %d candidates)",
                (time.perf_counter() - t0) * 1000,
                len(results),
                len(docs_and_scores) if 'docs_and_scores' in dir() else 0,
            )
            return results
        except Exception as exc:
            logger.warning("Qdrant search error: %s", exc)
            return []

    async def _strengthen_on_retrieval(self, docs: list) -> None:
        """
        Retrieval strengthens memories (reconsolidation effect):
          - Increment access_count
          - Update last_accessed (resets decay clock)
          - Extend half_life by RETRIEVAL_HALF_LIFE_BOOST days
        """
        try:
            for doc in docs:
                if not (hasattr(doc, "metadata") and doc.metadata):
                    continue
                point_id = doc.metadata.get("id")
                if not point_id:
                    continue

                try:
                    response = await self._qdrant_async.retrieve(
                        collection_name=_COLLECTION,
                        ids=[point_id],
                    )
                    if not response:
                        continue

                    payload = response[0].payload or {}
                    access_count = payload.get("access_count", 0) + 1
                    old_half_life = payload.get("half_life_days", DEFAULT_HALF_LIFE_DAYS)
                    new_half_life = old_half_life + RETRIEVAL_HALF_LIFE_BOOST

                    await self._qdrant_async.set_payload(
                        collection_name=_COLLECTION,
                        payload={
                            "access_count": access_count,
                            "last_accessed": time.time(),
                            "half_life_days": new_half_life,
                        },
                        points=[point_id],
                    )
                    logger.debug(
                        "Strengthened memory %s: access=%d, half_life=%.0fd→%.0fd",
                        point_id, access_count, old_half_life, new_half_life,
                    )
                except Exception as exc:
                    logger.debug("Failed to strengthen memory %s: %s", point_id, exc)
        except Exception as exc:
            logger.debug("Retrieval strengthening failed: %s", exc)

    async def search_long_term_with_scores(
        self, query: str, k: int = 3
    ) -> list[tuple[str, float]]:
        """
        Like search_long_term() but returns (text, score) tuples.
        Scores are weighted by current memory strength.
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
                    asyncio.create_task(self._strengthen_on_retrieval(docs[:k]))
                    return [(text, score) for score, text in ranked[:k]]

            scored_docs = await loop.run_in_executor(
                None, self.vector_store.similarity_search_with_score, query, k
            )
            asyncio.create_task(self._strengthen_on_retrieval([doc for doc, _ in scored_docs]))
            return [(doc.page_content, float(score)) for doc, score in scored_docs]

        except Exception as exc:
            logger.warning("Qdrant scored search error: %s", exc)
            return []

    # ── Combined context (adaptive search) ────────────────────────────────────

    async def build_context_messages(
        self, session_id: str, current_query: str
    ) -> tuple[list[dict[str, str]], list[str], list[str]]:
        """
        Returns:
          history   — recent turns as OpenAI-style messages
          memories  — relevant long-term snippets
          lessons   — relevant lessons from meta-learning

        All retrievals fired concurrently with asyncio.gather.
        Uses adaptive_search for memories (routes to insights when appropriate).
        """
        history, (insights, memories), lessons = await asyncio.gather(
            self.get_short_term(session_id),
            self.adaptive_search(current_query),
            self.get_relevant_lessons(current_query),
        )

        # Merge insights + memories, insights first (higher-level context)
        all_memories = insights + memories

        return history, all_memories, lessons

    # ── LLM-based fact extraction (multilingual) ─────────────────────────────

    async def _extract_facts(self, text: str) -> Optional[list[dict[str, str]]]:
        """Extract structured facts from text using LLM."""
        if self._llm is None:
            return None

        prompt = f"""Extract personal facts from this text. Return a JSON list of facts.
Each fact should have: type (name|profession|location|preference|hobby|relation|other), value, and confidence (0-1).

Text: {text}

Return only JSON like: [{{"type": "name", "value": "Charlie", "confidence": 0.9}}]"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self._llm.chat_completions(
                messages, max_tokens=256, temperature=0.3,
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
        user_content: str,
        assistant_content: str,
        session_id: str,
        base_importance: float = 0.5,
    ) -> None:
        """
        Background task: extract individual facts and store them separately.

        IMPORTANT: This does NOT re-store the full exchange text (that was
        already stored by store_exchange). It only extracts discrete facts
        and stores each one as its own memory with boosted importance.
        """
        try:
            combined = f"User: {user_content}\nAssistant: {assistant_content}"
            llm_facts = await self._extract_facts(combined)
            if not llm_facts:
                return

            high_confidence_facts = [
                f for f in llm_facts
                if isinstance(f.get("confidence"), (int, float))
                and float(f.get("confidence", 0)) >= 0.8
            ]
            if not high_confidence_facts:
                return

            # Store each extracted fact as its own memory (not the full text)
            for fact in high_confidence_facts[:3]:  # cap at 3 facts per exchange
                fact_text = f"[Fact: {fact.get('type', 'other')}] {fact.get('value', '')}"
                fact_importance = min(1.0, base_importance + 0.2)

                await self.add_to_long_term(
                    fact_text, session_id,
                    importance=fact_importance,
                )
                logger.debug("Stored extracted fact: %s", fact_text[:80])

        except Exception as exc:
            logger.debug("Async fact processing failed: %s", exc)

    # ── Tool usage lessons (meta-learning) ────────────────────────────────────

    async def store_lesson(
        self,
        lesson_text: str,
        context: str,
        *,
        category: str = "tool_usage",
        half_life_days: float = 14.0,
    ) -> None:
        """Store a learned lesson with decay metadata."""
        if self._qdrant_async is None:
            return

        combined = f"Context: {context}\nLesson: {lesson_text}"

        vector = await self._embed_text(combined)
        if vector is None:
            return

        try:
            await self._qdrant_async.upsert(
                collection_name=_LESSONS_COLLECTION,
                points=[
                    qdrant_models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "page_content": combined,
                            "category": category,
                            "strength": INITIAL_STRENGTH,
                            "half_life_days": half_life_days,
                            "created_at": time.time(),
                            "last_accessed": 0.0,
                            "access_count": 0,
                        },
                    )
                ],
            )
            logger.info(
                "Stored lesson (half_life=%.0fd): %s", half_life_days, lesson_text[:100]
            )
        except Exception as exc:
            logger.warning("Failed to store lesson: %s", exc)

    async def get_relevant_lessons(self, query: str, k: int = 3) -> list[str]:
        """Retrieve relevant lessons, filtered by current strength and relevance score."""
        if self._lessons_vector_store is None:
            return []
        try:
            loop = asyncio.get_running_loop()
            docs_and_scores = await loop.run_in_executor(
                None,
                self._lessons_vector_store.similarity_search_with_score,
                query, k * 2,  # fetch extra, filter by strength + relevance
            )

            # Filter by minimum relevance score
            MIN_LESSON_SCORE = 0.40
            filtered = [
                (d, score) for d, score in docs_and_scores
                if score >= MIN_LESSON_SCORE
            ]

            # Further filter by strength and return
            results = []
            for d, score in filtered:
                if len(results) >= k:
                    break
                # Check if memory is still strong enough
                meta = d.metadata or {} if hasattr(d, "metadata") else {}
                created_at = meta.get("created_at", time.time())
                half_life = meta.get("half_life_days", 14.0)
                last_accessed = meta.get("last_accessed", 0.0)
                access_count = meta.get("access_count", 0)
                strength = _compute_strength(
                    INITIAL_STRENGTH, created_at, half_life, last_accessed, access_count
                )
                if strength >= DECAY_PRUNE_THRESHOLD:
                    results.append(d.page_content)

            return results
        except Exception as exc:
            logger.warning("Failed to retrieve lessons: %s", exc)
            return []

    async def evaluate_and_store_lesson(
        self,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        session_id: str,
    ) -> None:
        """Evaluate tool usage patterns and store lessons if needed."""
        if self._llm is None:
            return

        try:
            has_tool_calls = any(
                m.get("tool_calls") for m in messages if m.get("role") == "assistant"
            )
            tool_results = [m for m in messages if m.get("role") == "tool"]

            if not has_tool_calls and not tool_results:
                return

            user_query = next(
                (m.get("content", "") for m in messages if m.get("role") == "user"),
                "",
            )
            final_response = _extract_content(
                response.get("choices", [{}])[0].get("message", {})
            )

            prompt = f"""Analyze this conversation for tool usage patterns and generate lessons.

User query: {user_query[:300]}
Final response: {final_response[:300]}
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

            result = await self._llm.chat_completions(
                [{"role": "user", "content": prompt}],
                max_tokens=256, temperature=0.3,
            )

            if isinstance(result, dict):
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                import json
                analysis = json.loads(content)
                if analysis.get("has_issue"):
                    # Error lessons get longer half-life
                    is_mistake = analysis.get("lesson_type") == "tool_mistake"
                    await self.store_lesson(
                        lesson_text=analysis.get("lesson", ""),
                        context=analysis.get("context", user_query),
                        category=analysis.get("lesson_type", "tool_usage"),
                        half_life_days=28.0 if is_mistake else 14.0,
                    )

        except Exception as exc:
            logger.debug("Lesson evaluation failed: %s", exc)

    # ── Insight Extraction (H-MEM Layer 3) ───────────────────────────────────

    async def _generate_insight(
        self, related_texts: list[str], context: str
    ) -> Optional[str]:
        """Generate a high-level insight from related memories."""
        if self._llm is None or not related_texts:
            return None

        combined_texts = "\n\n".join(related_texts[:5])

        prompt = f"""Analyze these related memories and generate a high-level insight or pattern.

Related memories:
{combined_texts[:1500]}

Context: {context[:200]}

Generate a concise insight (1-2 sentences) that captures the key pattern or learning.
Focus on: user preferences, recurring behaviors, important relationships, or valuable lessons.

Return JSON: {{"insight": "the insight text", "summary": "brief one-line summary"}}"""

        try:
            response = await self._llm.chat_completions(
                [{"role": "user", "content": prompt}],
                max_tokens=128, temperature=0.3,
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
        half_life_days: float = 60.0,
    ) -> Optional[str]:
        """Store an abstracted insight in the insights collection."""
        if self._qdrant_async is None:
            return None

        insight_id = str(uuid.uuid4())

        vector = await self._embed_text(insight)
        if vector is None:
            return None

        try:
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
                            "strength": INITIAL_STRENGTH,
                            "half_life_days": half_life_days,
                            "created_at": time.time(),
                            "last_accessed": 0.0,
                            "access_count": 0,
                        },
                    )
                ],
            )
            logger.info("Stored insight (half_life=%.0fd): %s", half_life_days, summary[:50])
            return insight_id
        except Exception as exc:
            logger.warning("Failed to store insight: %s", exc)
            return None

    # ── Memory Promotion ──────────────────────────────────────────────────────

    async def promote_memories_if_needed(self) -> int:
        """
        Promote frequently-accessed memories to insights.
        Returns the number promoted.

        FIX: uses with_vectors=True so search works, and respects strength.
        """
        if self._qdrant_async is None:
            return 0

        promoted_count = 0
        try:
            # Scroll with vectors so we can search for related memories
            response = await self._qdrant_async.scroll(
                collection_name=_COLLECTION,
                scroll_filter=None,
                limit=100,
                with_payload=True,
                with_vectors=True,  # FIX: was missing, caused silent failures
            )

            for point in response[0] if isinstance(response, tuple) else response.points:
                payload = point.payload or {}
                access_count = payload.get("access_count", 0)
                layer = payload.get("layer", MemoryLayer.RAW_EXCHANGE.value)

                # Only promote raw exchanges that have been accessed enough
                if access_count < ACCESS_COUNT_PROMOTE_THRESHOLD:
                    continue
                if layer == MemoryLayer.EXTRACTED_FACTS.value:
                    continue

                # Check strength — don't promote dying memories
                strength = _compute_strength(
                    payload.get("strength", INITIAL_STRENGTH),
                    payload.get("created_at", time.time()),
                    payload.get("half_life_days", DEFAULT_HALF_LIFE_DAYS),
                    payload.get("last_accessed", 0.0),
                    payload.get("access_count", 0),
                )
                if strength < 0.2:
                    continue

                # Find related memories to build insight from
                point_vector = point.vector
                if point_vector is None:
                    continue

                similar_response = await self._qdrant_async.search(
                    collection_name=_COLLECTION,
                    query_vector=point_vector,
                    limit=5,
                    score_threshold=0.7,
                )
                related = [
                    {"id": p.id, "payload": p.payload}
                    for p in similar_response
                    if p.id != point.id
                ]

                if related:
                    related_texts = [
                        m.get("payload", {}).get("page_content", "")
                        for m in related
                        if m.get("payload", {}).get("page_content")
                    ]
                    related_ids = [m["id"] for m in related]
                    context = payload.get("page_content", "")[:200]

                    insight = await self._generate_insight(related_texts, context)
                    if insight:
                        await self.store_insight(
                            insight=insight,
                            summary=insight[:100],
                            related_point_ids=related_ids,
                            context=context,
                        )

                # Mark as promoted
                await self._qdrant_async.set_payload(
                    collection_name=_COLLECTION,
                    payload={"layer": MemoryLayer.EXTRACTED_FACTS.value},
                    points=[point.id],
                )
                promoted_count += 1

            if promoted_count > 0:
                logger.info("Promoted %d memories to insights", promoted_count)

        except Exception as exc:
            logger.warning("Memory promotion failed: %s", exc)

        return promoted_count

    # ── Query Complexity Routing ──────────────────────────────────────────────

    def _estimate_query_complexity(self, query: str) -> str:
        """Estimate query complexity: 'simple', 'moderate', or 'complex'."""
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

    async def _search_insights(self, query: str, k: int) -> list[str]:
        """Search the insights layer and return text snippets."""
        if self._insights_vector_store is None:
            return []

        try:
            loop = asyncio.get_running_loop()
            docs_and_scores = await loop.run_in_executor(
                None, self._insights_vector_store.similarity_search_with_score, query, k
            )

            # Filter by minimum relevance to avoid injecting stale insights
            MIN_INSIGHT_SCORE = 0.40
            filtered = [
                (doc, score) for doc, score in docs_and_scores
                if score >= MIN_INSIGHT_SCORE
            ]

            # Track access on insights
            for doc, _ in filtered:
                if hasattr(doc, "metadata") and doc.metadata:
                    point_id = doc.metadata.get("id")
                    if point_id:
                        try:
                            await self._qdrant_async.set_payload(
                                collection_name=_INSIGHTS_COLLECTION,
                                payload={"last_accessed": time.time()},
                                points=[point_id],
                            )
                        except Exception:
                            pass

            return [doc.page_content for doc, _ in filtered]
        except Exception as exc:
            logger.debug("Insight search failed: %s", exc)
            return []

    async def adaptive_search(
        self, query: str, k: int = 3
    ) -> tuple[list[str], list[str]]:
        """
        Route query to appropriate memory layer based on complexity.

        Returns:
            (insights, memories) — insights from Layer 3, memories from Layer 1/2
        """
        complexity = self._estimate_query_complexity(query)
        insights: list[str] = []
        memories: list[str] = []

        if complexity == "complex":
            insights = await self._search_insights(query, k)
            if not insights:
                # Fallback to regular search if no insights exist yet
                memories = await self.search_long_term(query, k)
            else:
                # Also get some concrete memories for grounding
                memories = await self.search_long_term(query, max(1, k - len(insights)))

        elif complexity == "moderate":
            insights = await self._search_insights(query, min(2, k))
            memories = await self.search_long_term(query, max(1, k - len(insights)))

        else:  # simple
            memories = await self.search_long_term(query, k)

        logger.debug(
            "adaptive_search: complexity=%s, insights=%d, memories=%d",
            complexity, len(insights), len(memories),
        )
        return insights, memories

    # ── TTL Enforcement & Decay Pruning ──────────────────────────────────────

    async def _prune_decayed_memories(self, collection_name: str) -> int:
        """
        Delete memories whose strength has decayed below DECAY_PRUNE_THRESHOLD.

        This is the ACTUAL forgetting mechanism — without this, memories
        accumulate forever regardless of TTL/half-life values.

        Returns count of pruned memories.
        """
        if self._qdrant_async is None:
            return 0

        pruned = 0
        try:
            offset = None
            while True:
                response = await self._qdrant_async.scroll(
                    collection_name=collection_name,
                    scroll_filter=None,
                    limit=100,
                    with_payload=True,
                    offset=offset,
                )

                # Handle both tuple and object responses
                points = response[0] if isinstance(response, tuple) else response.points
                next_offset = response[1] if isinstance(response, tuple) else getattr(response, "next_page_offset", None)

                ids_to_delete = []
                for point in points:
                    payload = point.payload or {}
                    created_at = payload.get("created_at", 0)
                    half_life = payload.get("half_life_days", DEFAULT_HALF_LIFE_DAYS)
                    last_accessed = payload.get("last_accessed", 0.0)
                    initial_str = payload.get("strength", INITIAL_STRENGTH)
                    access_count = payload.get("access_count", 0)

                    # Skip memories without timestamps (legacy data)
                    if created_at == 0:
                        continue

                    strength = _compute_strength(initial_str, created_at, half_life, last_accessed, access_count)

                    if strength < DECAY_PRUNE_THRESHOLD:
                        ids_to_delete.append(point.id)
                        logger.debug(
                            "Pruning memory %s (strength=%.3f, half_life=%.0fd, age=%.0fd)",
                            point.id, strength, half_life,
                            (time.time() - created_at) / 86400,
                        )

                if ids_to_delete:
                    await self._qdrant_async.delete(
                        collection_name=collection_name,
                        points_selector=qdrant_models.PointIdsList(
                            points=ids_to_delete,
                        ),
                    )
                    pruned += len(ids_to_delete)

                if not next_offset:
                    break
                offset = next_offset

        except Exception as exc:
            logger.warning("Decay pruning failed for %s: %s", collection_name, exc)

        return pruned

    # ── Memory Consolidation ────────────────────────────────────────────────

    async def consolidate_memories(self) -> dict:
        """
        Periodic consolidation task that:
        1. Prunes decayed memories (real TTL enforcement!)
        2. Promotes frequently-accessed memories to insights
        3. Prunes decayed lessons and insights too

        Returns consolidation stats.
        """
        stats = {
            "pruned_memories": 0,
            "pruned_lessons": 0,
            "pruned_insights": 0,
            "promoted": 0,
            "started_at": time.time(),
        }

        # Step 1: Prune decayed memories from all collections
        stats["pruned_memories"] = await self._prune_decayed_memories(_COLLECTION)
        stats["pruned_lessons"] = await self._prune_decayed_memories(_LESSONS_COLLECTION)
        stats["pruned_insights"] = await self._prune_decayed_memories(_INSIGHTS_COLLECTION)

        # Step 2: Promote surviving frequently-accessed memories
        stats["promoted"] = await self.promote_memories_if_needed()

        stats["duration_seconds"] = time.time() - stats["started_at"]

        total_pruned = stats["pruned_memories"] + stats["pruned_lessons"] + stats["pruned_insights"]
        logger.info(
            "Consolidation complete: pruned=%d (mem=%d, lessons=%d, insights=%d), "
            "promoted=%d, duration=%.1fs",
            total_pruned,
            stats["pruned_memories"],
            stats["pruned_lessons"],
            stats["pruned_insights"],
            stats["promoted"],
            stats["duration_seconds"],
        )
        return stats

    # ── Background Consolidation Scheduler ──────────────────────────────────

    async def start_consolidation_scheduler(self, interval_seconds: int = 3600) -> None:
        """Start background task that runs consolidation periodically."""
        self._consolidation_interval = interval_seconds

        async def _run_periodic():
            # Run first consolidation after a short delay (let the system warm up)
            await asyncio.sleep(30)
            while True:
                try:
                    await self.consolidate_memories()
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("Periodic consolidation error: %s", exc)
                try:
                    await asyncio.sleep(self._consolidation_interval)
                except asyncio.CancelledError:
                    break

        self._consolidation_task = asyncio.create_task(_run_periodic())
        print(
            f"✓ Consolidation scheduler started (interval={self._consolidation_interval}s)"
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

    # ── Memory stats (for debugging / monitoring) ────────────────────────────

    async def get_memory_stats(self) -> dict:
        """Return stats about memory health across all collections."""
        stats = {}
        try:
            for name in (_COLLECTION, _LESSONS_COLLECTION, _INSIGHTS_COLLECTION):
                try:
                    info = await self._qdrant_async.get_collection(name)
                    count = info.points_count

                    # Sample strength distribution
                    strong = 0
                    weak = 0
                    dying = 0
                    response = await self._qdrant_async.scroll(
                        collection_name=name, limit=min(count, 200), with_payload=True,
                    )
                    points = response[0] if isinstance(response, tuple) else response.points
                    for point in points:
                        payload = point.payload or {}
                        s = _compute_strength(
                            payload.get("strength", INITIAL_STRENGTH),
                            payload.get("created_at", time.time()),
                            payload.get("half_life_days", DEFAULT_HALF_LIFE_DAYS),
                            payload.get("last_accessed", 0.0),
                            payload.get("access_count", 0),
                        )
                        if s >= 0.5:
                            strong += 1
                        elif s >= DECAY_PRUNE_THRESHOLD:
                            weak += 1
                        else:
                            dying += 1

                    stats[name] = {
                        "total": count,
                        "strong": strong,
                        "weak": weak,
                        "dying": dying,
                    }
                except Exception:
                    stats[name] = {"total": 0, "error": True}
        except Exception as exc:
            logger.warning("Failed to get memory stats: %s", exc)
        return stats

    # ── Cleanup ───────────────────────────────────────────────────────────────

    async def close(self) -> None:
        await self.stop_consolidation_scheduler()
        await self.redis_client.aclose()
        await self._qdrant_async.close()
        self._qdrant_sync.close()


def _extract_content(message: dict[str, Any]) -> str:
    """Extract content from a message, falling back to reasoning_content."""
    content = (message.get("content") or "").strip()
    if content:
        return content
    return (message.get("reasoning_content") or "").strip()
