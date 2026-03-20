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

Fixes vs previous version:
  - MemoryManager now accepts constructor args instead of bare os.getenv calls
  - add_to_short_term no longer crashes on empty conversation_history
  - get_short_term: removed stale .decode() (redis client uses decode_responses=True)
  - add_to_long_term: uses _get_embeddings() instead of always-None self.embedding_model
  - Qdrant vector dim is derived from the model at runtime, not hard-coded to 384
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

import qdrant_client
import redis
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client.http import models as qdrant_models

logger = logging.getLogger(__name__)

# ── Tunables ──────────────────────────────────────────────────────────────────

# Minimum combined character length of user+assistant text before we even
# consider storing the exchange.  Filters out trivial one-liners like "ok" / "thanks".
MIN_STORE_CHARS: int = 80

# Cosine similarity threshold for deduplication.
# If the closest existing point scores >= this value, we skip the write.
# Range 0–1.  0.92 is tight enough to block exact repeats while allowing
# updated / extended versions of the same fact to be stored.
DEDUP_THRESHOLD: float = 0.92

# Keywords that bypass the dedup check — explicit user intent wins.
_EXPLICIT_STORE_KEYWORDS: tuple[str, ...] = ("remember", "save", "note that")

# Collection name in Qdrant.
_COLLECTION = "llama_memories"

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


class MemoryManager:
    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_history: int = 10,
    ) -> None:
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            decode_responses=True,
        )
        self.qdrant_client = qdrant_client.QdrantClient(
            host=qdrant_host,
            port=qdrant_port,
        )
        self.embedding_model_name = embedding_model
        self.max_history = max_history
        self.vector_store: Optional[QdrantVectorStore] = None
        self._embeddings: Optional[HuggingFaceEmbeddings] = None

    # ── Init ──────────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Connect to Redis + Qdrant and create the collection if needed."""
        self.redis_client.ping()

        embeddings = self._get_embeddings()
        vector_dim = self._vector_dim(embeddings)

        if not self.qdrant_client.collection_exists(_COLLECTION):
            self.qdrant_client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )

        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=_COLLECTION,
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

    # ── Short-term memory (Redis) ─────────────────────────────────────────────

    def add_to_short_term(
        self, session_id: str, user_msg: str, assistant_msg: str
    ) -> None:
        """
        Prepend a turn to the Redis list for this session.
        Stored as "user|||assistant" to avoid ambiguity with colons in text.
        """
        key = f"conversation:{session_id}"
        self.redis_client.lpush(key, f"{user_msg}|||{assistant_msg}")
        self.redis_client.ltrim(key, 0, self.max_history - 1)

    def get_short_term(self, session_id: str) -> list[dict[str, str]]:
        """
        Return recent history as an OpenAI-style messages list, oldest-first.
        lpush prepends so lrange returns newest-first; we reverse before returning.
        """
        raw = self.redis_client.lrange(f"conversation:{session_id}", 0, -1)
        messages: list[dict[str, str]] = []
        for entry in reversed(raw):
            parts = entry.split("|||", 1)
            if len(parts) == 2:
                messages.append({"role": "user", "content": parts[0]})
                messages.append({"role": "assistant", "content": parts[1]})
        return messages

    def clear_short_term(self, session_id: str) -> None:
        self.redis_client.delete(f"conversation:{session_id}")

    # ── Long-term memory (Qdrant) ─────────────────────────────────────────────

    def _is_duplicate(self, text: str) -> bool:
        """
        Return True when a sufficiently similar point already exists in Qdrant.

        Uses query_points() (qdrant-client >= 1.7 — replaces the removed
        search() method) to find the nearest neighbour and checks whether its
        score exceeds DEDUP_THRESHOLD.
        """
        if self.vector_store is None:
            return False
        try:
            embeddings = self._get_embeddings()
            vector = embeddings.embed_query(text)
            response = self.qdrant_client.query_points(
                collection_name=_COLLECTION,
                query=vector,
                limit=1,
                score_threshold=DEDUP_THRESHOLD,
            )
            return len(response.points) > 0
        except Exception as exc:
            logger.warning("Dedup check failed (will store anyway): %s", exc)
            return False

    def add_to_long_term(
        self, text: str, session_id: str, *, force: bool = False
    ) -> None:
        """
        Store a text snippet as a vector in Qdrant.

        Args:
            text       : the content to embed and store.
            session_id : associated session (stored in payload metadata).
            force      : bypass dedup check (used for explicit user commands).
        """
        if self.vector_store is None:
            return
        if not force and self._is_duplicate(text):
            logger.debug(
                "Skipping duplicate memory (similarity >= %.2f)", DEDUP_THRESHOLD
            )
            return
        try:
            self.vector_store.add_texts(
                texts=[text],
                metadatas=[{"session_id": session_id}],
                ids=[str(uuid.uuid4())],
            )
            logger.debug("Stored memory (%d chars, session=%s)", len(text), session_id)
        except Exception as exc:
            logger.warning("Failed to store long-term memory: %s", exc)

    def store_exchange(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
    ) -> None:
        """
        Organic memory persistence — called after every completed exchange.

        Decision logic:
          1. Skip if the combined text is too short (< MIN_STORE_CHARS).
             Avoids polluting the store with greetings, confirmations, etc.
          2. If the user message contains an explicit store keyword
             ("remember", "save", "note that"), store with force=True so
             dedup is skipped — the user's intent takes priority.
          3. Otherwise run the similarity dedup check: skip if a near-
             identical point already exists (score >= DEDUP_THRESHOLD).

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
        self.add_to_long_term(combined, session_id, force=explicit)

    def search_long_term(self, query: str, k: int = 3) -> list[str]:
        """Return the k most semantically similar stored snippets."""
        if self.vector_store is None:
            return []
        try:
            docs = self.vector_store.similarity_search(query, k=k)
            return [d.page_content for d in docs]
        except Exception as exc:
            logger.warning("Qdrant search error: %s", exc)
            return []

    # ── Combined context ──────────────────────────────────────────────────────

    def build_context_messages(
        self, session_id: str, current_query: str
    ) -> tuple[list[dict[str, str]], list[str]]:
        """
        Returns:
          history   — recent turns as OpenAI-style messages (injected before user turn)
          memories  — relevant long-term snippets (injected into system prompt)
        """
        return (
            self.get_short_term(session_id),
            self.search_long_term(current_query),
        )

    # ── Cleanup ───────────────────────────────────────────────────────────────

    async def close(self) -> None:
        self.redis_client.close()
