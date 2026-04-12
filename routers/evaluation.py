"""
router-llama / routers/evaluation.py

REST API endpoints for the auto-evaluation system.

Supports both the legacy AutoEvaluator and the new DAG-based GraphEvaluator.

Endpoints:
  POST /v1/evaluate              — Run evaluation on recent conversations (on-demand)
  POST /v1/evaluate/exchange     — Evaluate a single exchange (DAG mode)
  POST /v1/evaluate/rerun        — Re-evaluate ALL Redis conversations (SSE progress)
  GET  /v1/evaluate/analysis     — Deep analysis of DAG eval results
  GET  /v1/evaluate/trends       — Get evaluation score trends over N days
  GET  /v1/evaluate/stats        — Get evaluator status and statistics
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

router = APIRouter(prefix="/v1/evaluate", tags=["evaluation"])


def _get_evaluator(request: Request):
    """Get the evaluator from app.state, raise 503 if unavailable."""
    evaluator = getattr(request.app.state, "auto_evaluator", None)
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail="Evaluator not initialized. Check server logs.",
        )
    return evaluator


@router.post("")
async def run_evaluation(
    request: Request,
    max_exchanges: int = Query(default=10, ge=1, le=50, description="Max exchanges to evaluate"),
):
    """
    Run auto-evaluation on recent conversations.

    Evaluates the last N exchanges from Redis memory using the evaluation
    model as judge.  Supports both legacy AutoEvaluator (monolithic prompt)
    and the new DAG-based GraphEvaluator (5-node evaluation graph).

    Returns aggregated scores and individual results.
    """
    evaluator = _get_evaluator(request)

    try:
        result = await evaluator.evaluate_recent(max_exchanges=max_exchanges)
        # GraphEvaluator.evaluate_recent() returns a dict directly
        # AutoEvaluator.evaluate_recent() returns an EvalSummary with .to_dict()
        if hasattr(result, "to_dict"):
            return {"status": "completed", **result.to_dict()}
        return {"status": "completed", **result}
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {exc}",
        )


class ExchangeEvalRequest(BaseModel):
    """Request body for single exchange evaluation."""
    user_message: str
    assistant_message: str
    session_id: str = ""
    tool_calls_made: list[dict] = []
    tools_available: list[dict] = []
    tool_results: list[dict] = []
    memory_context: str = ""
    lessons_context: str = ""


@router.post("/exchange")
async def evaluate_exchange(
    request: Request,
    body: ExchangeEvalRequest,
):
    """
    Evaluate a single exchange using the DAG EvalGraph.

    This endpoint provides full DAG evaluation with per-node results:
    - tool_correctness: Were tool calls valid and successful?
    - hallucination_detection: Did the response contain fabricated information?
    - memory_coherence: Was injected memory used appropriately?
    - response_quality: G-Eval style quality assessment (relevancy, helpfulness, coherence)
    - tool_usage_appropriateness: Should tools have been used differently?

    Only available when the GraphEvaluator (DAG mode) is active.
    Falls back to legacy scoring if only AutoEvaluator is available.
    """
    evaluator = _get_evaluator(request)

    # Check if we have the DAG evaluator
    if hasattr(evaluator, "evaluate_exchange_rich"):
        try:
            from models.eval_graph import EvalExchange

            exchange = EvalExchange(
                user_message=body.user_message,
                assistant_message=body.assistant_message,
                session_id=body.session_id,
                tool_calls_made=body.tool_calls_made,
                tools_available=body.tools_available,
                tool_results=body.tool_results,
                memory_context=body.memory_context,
                lessons_context=body.lessons_context,
            )
            result = await evaluator.evaluate_exchange_rich(exchange)
            return {
                "status": "completed",
                "eval_version": "dag_v1",
                **result.to_dict(),
            }
        except Exception as exc:
            logger.error("DAG exchange evaluation failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Evaluation failed: {exc}",
            )
    else:
        # Fallback to legacy single-exchange evaluation
        try:
            result = await evaluator.evaluate_exchange(
                user_message=body.user_message,
                assistant_message=body.assistant_message,
                session_id=body.session_id,
            )
            return {
                "status": "completed",
                "eval_version": "legacy",
                **result.to_dict(),
            }
        except Exception as exc:
            logger.error("Legacy exchange evaluation failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Evaluation failed: {exc}",
            )


@router.post("/rerun")
async def rerun_evaluation(
    request: Request,
    concurrency: int = Query(default=3, ge=1, le=10, description="Parallel evaluations"),
    skip_short: int = Query(default=15, ge=0, description="Skip if assistant < N chars"),
):
    """
    Re-evaluate ALL Redis conversations through the DAG EvalGraph.

    Returns a Server-Sent Events (SSE) stream with real-time progress:

        data: {"type": "start", "total": 1014, "concurrency": 3}
        data: {"type": "progress", "done": 1, "total": 1014, "verdict": "pass", "score": 0.85, ...}
        data: {"type": "progress", "done": 2, "total": 1014, "verdict": "fail", "score": 0.12, ...}
        ...
        data: {"type": "done", "total_evaluated": 987, "summary": {...}}

    Use `curl -N` or EventSource to consume the stream.
    Only available with GraphEvaluator (DAG mode).
    """
    evaluator = _get_evaluator(request)

    if not hasattr(evaluator, "rerun_all"):
        raise HTTPException(
            status_code=501,
            detail="Re-evaluation requires GraphEvaluator (DAG mode).",
        )

    async def _sse_generator():
        try:
            async for event in evaluator.rerun_all(
                concurrency=concurrency, skip_short=skip_short
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.error("Re-evaluation stream error: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        content=_sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Keep-Alive": "timeout=3600",
        },
    )


@router.get("/analysis")
async def get_analysis(
    request: Request,
    days: int = Query(default=30, ge=1, le=365, description="Days to analyze"),
    limit: int = Query(default=2000, ge=100, le=10000, description="Max points to scan"),
):
    """
    Deep analysis of all DAG evaluation results stored in Qdrant.

    Returns:
    - Overall stats: total evaluations, average score, pass rate, verdict distribution
    - Score histogram: distribution in 0.1 buckets (0.0-1.0)
    - Per-node breakdown: average score, fail rate, verdict counts per DAG node
    - Daily trends: per-day score averages and verdict counts
    - Top hallucination types: most common fabrication categories
    - Top tool issues: most common tool-related problems

    Only available with GraphEvaluator (DAG mode).
    """
    evaluator = _get_evaluator(request)

    if not hasattr(evaluator, "analyze"):
        raise HTTPException(
            status_code=501,
            detail="Analysis requires GraphEvaluator (DAG mode).",
        )

    try:
        result = await evaluator.analyze(days=days, limit=limit)
        return result
    except Exception as exc:
        logger.error("Analysis failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/trends")
async def get_trends(
    request: Request,
    days: int = Query(default=7, ge=1, le=90, description="Number of days to look back"),
):
    """
    Get evaluation score trends over the last N days.

    Returns daily average scores and overall statistics.
    When using the DAG evaluator, also includes verdict distribution.
    """
    evaluator = _get_evaluator(request)

    try:
        trends = await evaluator.get_trends(days=days)
        return trends
    except Exception as exc:
        logger.error("Failed to get trends: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/stats")
async def get_stats(request: Request):
    """
    Get evaluator status and basic statistics.

    Returns initialization status, collection size, last evaluation time,
    and (for DAG mode) the evaluation model and node list.
    """
    evaluator = _get_evaluator(request)

    try:
        stats = await evaluator.stats()
        return stats
    except Exception as exc:
        logger.error("Failed to get stats: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
