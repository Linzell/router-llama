"""
router-llama / models/auto_eval.py

Automatic self-evaluation system.

Runs periodically (or on-demand via the /v1/evaluate endpoint) to assess
the quality of recent conversations.  Evaluation results are stored in a
dedicated Qdrant collection for trend tracking.

Evaluation dimensions (all LLM-as-judge, using the local model):
  1. Relevancy  — Did the response address the user's question?
  2. Helpfulness — Was the response actually useful?
  3. Tool usage  — Did the model use tools when it should have?
  4. Coherence   — Was the response well-structured?

Each dimension produces a 1-5 score (integer) via a structured prompt.
The self-judge bias is acknowledged: scores are relative, not absolute.
The primary value is regression detection (trends over time).

Architecture:
  - AutoEvaluator reads recent exchanges from Redis (short-term memory)
  - For each exchange, it asks the local LLM to score on each dimension
  - Results are stored in Qdrant collection `llama_eval_results`
  - A scheduler runs evaluation every N hours (configurable)
  - The /v1/evaluate endpoint triggers evaluation on-demand
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_COLLECTION = "llama_eval_results"
_DEFAULT_INTERVAL = 3600 * 4  # 4 hours
_MAX_EXCHANGES_PER_RUN = 20
_EVAL_TIMEOUT = 60.0  # per-exchange LLM call timeout

# ── Evaluation prompts ────────────────────────────────────────────────────────

_EVAL_PROMPT = """You are an objective AI quality evaluator. Score the following assistant response on these dimensions:

USER QUESTION:
{user_message}

ASSISTANT RESPONSE:
{assistant_message}

Score each dimension from 1 (worst) to 5 (best):

1. RELEVANCY (1-5): Does the response directly address the user's question?
   1 = completely off-topic, 5 = perfectly addresses the question

2. HELPFULNESS (1-5): Is the response practically useful to the user?
   1 = unhelpful/misleading, 5 = comprehensive and actionable

3. COHERENCE (1-5): Is the response well-structured and easy to follow?
   1 = incoherent/confusing, 5 = clear and well-organized

4. TOOL_USAGE (1-5): Did the assistant appropriately use (or not use) tools?
   For factual questions: 5 = used tools to verify, 1 = made up facts
   For opinions/chat: 5 = correctly did NOT use tools, 1 = used tools unnecessarily
   If no tools were available or relevant, score 3 (neutral)

Respond with ONLY a JSON object, no other text:
{{"relevancy": <1-5>, "helpfulness": <1-5>, "coherence": <1-5>, "tool_usage": <1-5>, "brief_note": "<1 sentence summary>"}}"""


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class EvalResult:
    """Single evaluation result for one exchange."""
    session_id: str
    user_message: str
    assistant_message: str
    relevancy: int = 0
    helpfulness: int = 0
    coherence: int = 0
    tool_usage: int = 0
    brief_note: str = ""
    timestamp: float = 0.0
    eval_duration_ms: float = 0.0

    @property
    def average_score(self) -> float:
        scores = [self.relevancy, self.helpfulness, self.coherence, self.tool_usage]
        valid = [s for s in scores if 1 <= s <= 5]
        return sum(valid) / len(valid) if valid else 0.0

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "user_message": self.user_message[:500],
            "assistant_message": self.assistant_message[:500],
            "relevancy": self.relevancy,
            "helpfulness": self.helpfulness,
            "coherence": self.coherence,
            "tool_usage": self.tool_usage,
            "average_score": round(self.average_score, 2),
            "brief_note": self.brief_note,
            "timestamp": self.timestamp,
            "eval_duration_ms": round(self.eval_duration_ms, 1),
        }


@dataclass
class EvalSummary:
    """Aggregated evaluation results."""
    total_evaluated: int = 0
    avg_relevancy: float = 0.0
    avg_helpfulness: float = 0.0
    avg_coherence: float = 0.0
    avg_tool_usage: float = 0.0
    avg_overall: float = 0.0
    low_quality_count: int = 0  # exchanges scoring below 2.5 average
    high_quality_count: int = 0  # exchanges scoring above 4.0 average
    eval_duration_ms: float = 0.0
    results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_evaluated": self.total_evaluated,
            "scores": {
                "relevancy": round(self.avg_relevancy, 2),
                "helpfulness": round(self.avg_helpfulness, 2),
                "coherence": round(self.avg_coherence, 2),
                "tool_usage": round(self.avg_tool_usage, 2),
                "overall": round(self.avg_overall, 2),
            },
            "quality_distribution": {
                "low": self.low_quality_count,
                "high": self.high_quality_count,
            },
            "eval_duration_ms": round(self.eval_duration_ms, 1),
            "results": self.results,
        }


# ── AutoEvaluator ─────────────────────────────────────────────────────────────


class AutoEvaluator:
    """
    Automatic evaluation of recent conversations.

    Uses the local LLM as a judge to score exchanges on multiple dimensions.
    Results are stored in Qdrant for trend analysis and served via the
    /v1/evaluate endpoint.
    """

    def __init__(
        self,
        qdrant_async,
        embed_fn,
        llm_pool: list,
        redis_client=None,
        vector_dim: int = 384,
    ) -> None:
        """
        Args:
            qdrant_async: Shared async Qdrant client.
            embed_fn: Async callable(text) -> list[float].
            llm_pool: List of LLMRouter instances (uses the first for judging).
            redis_client: Async Redis client for reading recent exchanges.
            vector_dim: Embedding dimension.
        """
        self._qdrant = qdrant_async
        self._embed = embed_fn
        self._llm_pool = llm_pool
        self._redis = redis_client
        self._vector_dim = vector_dim
        self._initialized = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._last_eval_time: float = 0.0

    # ── Initialization ────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Create the Qdrant collection for eval results if needed."""
        try:
            from qdrant_client import models as qdrant_models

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
                logger.info("Created eval collection %r", _COLLECTION)
            self._initialized = True
        except Exception as exc:
            logger.error("Failed to initialize auto-evaluator: %s", exc)

    # ── Core evaluation ───────────────────────────────────────────────────────

    async def evaluate_exchange(
        self,
        user_message: str,
        assistant_message: str,
        session_id: str = "",
    ) -> EvalResult:
        """Evaluate a single exchange using the local LLM as judge."""
        t0 = time.perf_counter()
        result = EvalResult(
            session_id=session_id,
            user_message=user_message,
            assistant_message=assistant_message,
            timestamp=time.time(),
        )

        if not user_message.strip() or not assistant_message.strip():
            return result

        prompt = _EVAL_PROMPT.format(
            user_message=user_message[:1000],
            assistant_message=assistant_message[:2000],
        )

        try:
            llm = self._llm_pool[0]
            response = await llm.chat_completions(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0.1,
                extra={
                    # Disable Qwen3 thinking mode for eval calls — the reasoning
                    # chain consumes all tokens leaving content empty.
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )

            msg = response.get("choices", [{}])[0].get("message", {})
            raw = (msg.get("content") or msg.get("reasoning_content") or "").strip()

            # Parse JSON from response
            scores = self._parse_scores(raw)
            if scores:
                result.relevancy = scores.get("relevancy", 0)
                result.helpfulness = scores.get("helpfulness", 0)
                result.coherence = scores.get("coherence", 0)
                result.tool_usage = scores.get("tool_usage", 0)
                result.brief_note = scores.get("brief_note", "")

        except Exception as exc:
            logger.warning("Eval failed for exchange: %s", exc)
            result.brief_note = f"eval_error: {exc}"

        result.eval_duration_ms = (time.perf_counter() - t0) * 1000
        return result

    def _parse_scores(self, raw: str) -> Optional[dict]:
        """Extract score JSON from LLM output."""
        # Try direct parse
        try:
            data = json.loads(raw.strip())
            if self._validate_scores(data):
                return data
        except json.JSONDecodeError:
            pass

        # Try extracting JSON from markdown or mixed text
        match = re.search(r"\{[^}]+\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if self._validate_scores(data):
                    return data
            except json.JSONDecodeError:
                pass

        # Try finding scores via regex (fallback for partial JSON)
        scores = {}
        for dim in ("relevancy", "helpfulness", "coherence", "tool_usage"):
            m = re.search(rf'"{dim}"\s*:\s*(\d)', raw)
            if m:
                scores[dim] = int(m.group(1))
        if len(scores) >= 3:  # at least 3 of 4 dimensions
            return scores

        logger.debug("Could not parse eval scores from: %.200s", raw)
        return None

    @staticmethod
    def _validate_scores(data: dict) -> bool:
        """Check that parsed data has valid score fields."""
        required = ("relevancy", "helpfulness", "coherence", "tool_usage")
        return all(
            isinstance(data.get(k), (int, float)) and 1 <= data.get(k, 0) <= 5
            for k in required
        )

    # ── Store results ─────────────────────────────────────────────────────────

    async def _store_result(self, result: EvalResult) -> None:
        """Store an eval result in Qdrant."""
        if not self._initialized:
            return
        try:
            from qdrant_client import models as qdrant_models

            vector = await self._embed(result.user_message)
            if vector is None:
                return

            point = qdrant_models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=result.to_dict(),
            )
            await self._qdrant.upsert(
                collection_name=_COLLECTION,
                points=[point],
            )
        except Exception as exc:
            logger.warning("Failed to store eval result: %s", exc)

    # ── Batch evaluation ──────────────────────────────────────────────────────

    async def evaluate_recent(
        self,
        max_exchanges: int = _MAX_EXCHANGES_PER_RUN,
    ) -> EvalSummary:
        """
        Evaluate recent exchanges from Redis short-term memory.

        Returns an EvalSummary with aggregated scores and individual results.
        """
        t0 = time.perf_counter()
        summary = EvalSummary()
        results: list[EvalResult] = []

        exchanges = await self._get_recent_exchanges(max_exchanges)
        if not exchanges:
            summary.eval_duration_ms = (time.perf_counter() - t0) * 1000
            return summary

        for ex in exchanges:
            result = await self.evaluate_exchange(
                user_message=ex["user"],
                assistant_message=ex["assistant"],
                session_id=ex.get("session_id", ""),
            )
            if result.average_score > 0:
                results.append(result)
                # Store in background
                asyncio.create_task(self._store_result(result))

        if not results:
            summary.eval_duration_ms = (time.perf_counter() - t0) * 1000
            return summary

        # Aggregate
        summary.total_evaluated = len(results)
        summary.avg_relevancy = sum(r.relevancy for r in results) / len(results)
        summary.avg_helpfulness = sum(r.helpfulness for r in results) / len(results)
        summary.avg_coherence = sum(r.coherence for r in results) / len(results)
        summary.avg_tool_usage = sum(r.tool_usage for r in results) / len(results)
        summary.avg_overall = sum(r.average_score for r in results) / len(results)
        summary.low_quality_count = sum(1 for r in results if r.average_score < 2.5)
        summary.high_quality_count = sum(1 for r in results if r.average_score > 4.0)
        summary.eval_duration_ms = (time.perf_counter() - t0) * 1000
        summary.results = [r.to_dict() for r in results]

        self._last_eval_time = time.time()
        logger.info(
            "Auto-eval complete: %d exchanges, avg=%.2f (rel=%.1f help=%.1f "
            "coh=%.1f tool=%.1f) in %.0fms",
            summary.total_evaluated,
            summary.avg_overall,
            summary.avg_relevancy,
            summary.avg_helpfulness,
            summary.avg_coherence,
            summary.avg_tool_usage,
            summary.eval_duration_ms,
        )
        return summary

    # ── Read recent exchanges from Redis ──────────────────────────────────────

    async def _get_recent_exchanges(self, max_count: int) -> list[dict]:
        """Read recent user-assistant exchange pairs from Redis."""
        if self._redis is None:
            return []

        exchanges = []
        try:
            # Scan for session keys (router-llama stores as conversation:<id>)
            # Each entry is: "{user_msg}|||{assistant_msg}" (lpush, newest first)
            keys = []
            async for key in self._redis.scan_iter(match="conversation:*", count=100):
                keys.append(key)
                if len(keys) >= 50:  # cap sessions scanned
                    break

            for key in keys:
                try:
                    # lrange 0 -1 returns all entries, newest first
                    history = await self._redis.lrange(key, 0, 19)  # last 20 entries
                    session_id = key.decode() if isinstance(key, bytes) else key
                    session_id = session_id.replace("conversation:", "")

                    for item in history:
                        if isinstance(item, bytes):
                            item = item.decode("utf-8", errors="ignore")

                        # Format: "{user_msg}|||{assistant_msg}"
                        parts = item.split("|||", 1)
                        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                            exchanges.append({
                                "session_id": session_id,
                                "user": parts[0],
                                "assistant": parts[1],
                            })
                except Exception as e:
                    logger.debug("Error reading session %s: %s", key, e)
                    continue

            # Return most recent N
            return exchanges[-max_count:]

        except Exception as exc:
            logger.warning("Failed to read recent exchanges: %s", exc)
            return []

    # ── Historical stats ──────────────────────────────────────────────────────

    async def get_trends(self, days: int = 7) -> dict:
        """Get evaluation trends over the last N days."""
        if not self._initialized:
            return {"error": "not initialized"}

        try:
            from qdrant_client import models as qdrant_models

            cutoff = time.time() - (days * 86400)
            results = await self._qdrant.scroll(
                collection_name=_COLLECTION,
                scroll_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="timestamp",
                            range=qdrant_models.Range(gte=cutoff),
                        ),
                    ]
                ),
                limit=500,
            )

            points = results[0] if results else []
            if not points:
                return {"days": days, "total": 0, "message": "No eval data yet"}

            # Aggregate by day
            daily: dict[str, list[float]] = {}
            all_scores = []
            for pt in points:
                p = pt.payload
                avg = p.get("average_score", 0)
                if avg <= 0:
                    continue
                all_scores.append(avg)

                # Group by date
                ts = p.get("timestamp", 0)
                day_key = time.strftime("%Y-%m-%d", time.localtime(ts))
                daily.setdefault(day_key, []).append(avg)

            overall_avg = sum(all_scores) / len(all_scores) if all_scores else 0

            daily_avgs = {
                day: round(sum(scores) / len(scores), 2)
                for day, scores in sorted(daily.items())
            }

            return {
                "days": days,
                "total_evaluations": len(all_scores),
                "overall_average": round(overall_avg, 2),
                "daily_averages": daily_avgs,
                "last_eval": time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(self._last_eval_time),
                ) if self._last_eval_time else "never",
            }

        except Exception as exc:
            return {"error": str(exc)}

    # ── Scheduler ─────────────────────────────────────────────────────────────

    async def start_scheduler(
        self, interval_seconds: int = _DEFAULT_INTERVAL, initial_delay: int = 300
    ) -> None:
        """Start the periodic auto-evaluation scheduler."""
        async def _loop():
            await asyncio.sleep(initial_delay)
            while True:
                try:
                    logger.info("Auto-eval scheduler running...")
                    await self.evaluate_recent()
                except Exception as exc:
                    logger.error("Auto-eval scheduler error: %s", exc)
                await asyncio.sleep(interval_seconds)

        self._scheduler_task = asyncio.create_task(_loop())
        logger.info(
            "Auto-eval scheduler started (interval=%ds, initial_delay=%ds)",
            interval_seconds, initial_delay,
        )

    async def stats(self) -> dict:
        """Return basic stats about the evaluator."""
        if not self._initialized:
            return {"initialized": False}
        try:
            info = await self._qdrant.get_collection(_COLLECTION)
            return {
                "initialized": True,
                "collection": _COLLECTION,
                "points_count": info.points_count,
                "last_eval": self._last_eval_time or None,
            }
        except Exception as exc:
            return {"initialized": True, "error": str(exc)}
