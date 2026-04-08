"""
router-llama / routers/evaluation.py

REST API endpoints for the auto-evaluation system.

Endpoints:
  POST /v1/evaluate          — Run evaluation on recent conversations (on-demand)
  GET  /v1/evaluate/trends   — Get evaluation score trends over N days
  GET  /v1/evaluate/stats    — Get evaluator status and statistics
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/evaluate", tags=["evaluation"])


def _get_evaluator(request: Request):
    """Get the AutoEvaluator from app.state, raise 503 if unavailable."""
    evaluator = getattr(request.app.state, "auto_evaluator", None)
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail="Auto-evaluator not initialized. Check server logs.",
        )
    return evaluator


@router.post("")
async def run_evaluation(
    request: Request,
    max_exchanges: int = Query(default=10, ge=1, le=50, description="Max exchanges to evaluate"),
):
    """
    Run auto-evaluation on recent conversations.

    Evaluates the last N exchanges from Redis memory using the local LLM
    as a judge.  Each exchange is scored on relevancy, helpfulness, coherence,
    and tool usage (1-5 scale).

    Returns aggregated scores and individual results.
    """
    evaluator = _get_evaluator(request)

    try:
        summary = await evaluator.evaluate_recent(max_exchanges=max_exchanges)
        return {
            "status": "completed",
            **summary.to_dict(),
        }
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {exc}",
        )


@router.get("/trends")
async def get_trends(
    request: Request,
    days: int = Query(default=7, ge=1, le=90, description="Number of days to look back"),
):
    """
    Get evaluation score trends over the last N days.

    Returns daily average scores and overall statistics.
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

    Returns initialization status, collection size, and last evaluation time.
    """
    evaluator = _get_evaluator(request)

    try:
        stats = await evaluator.stats()
        return stats
    except Exception as exc:
        logger.error("Failed to get stats: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
