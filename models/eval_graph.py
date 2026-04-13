"""
router-llama / models/eval_graph.py

DAG-Based Multi-Model Evaluation System (2025 architecture).

This module implements a Deep Acyclic Graph (DAG) evaluation engine inspired
by DeepEval's DAG metric pattern and multi-agent-as-judge research (2025).

Architecture overview
─────────────────────
  Exchange (user_msg, assistant_msg, tool_calls, memory_context)
       │
       ▼
  ┌─────────────────────────────────────────────┐
  │            EvalGraph (DAG Engine)            │
  │  Executes nodes in topological order        │
  │  Routes each node to the eval model (Qwen)  │
  └──────────┬──────────┬──────────┬────────────┘
             │          │          │
     ┌───────▼──┐ ┌─────▼────┐ ┌──▼───────────────┐
     │  Layer 1 │ │ Layer 1  │ │  Layer 1          │
     │ToolCorr  │ │ HalDet   │ │ MemoryCoherence   │
     │(determ.) │ │(LLM)     │ │ (LLM)             │
     └────┬─────┘ └────┬─────┘ └────────┬──────────┘
          │            │                │
     ┌────▼────────────▼────────────────▼────┐
     │            Layer 2                     │
     │  ResponseQuality (G-Eval, subjective) │
     │  ToolUsageAppropriateness             │
     │  Uses Layer 1 results as context      │
     └─────────────────┬─────────────────────┘
                       │
     ┌─────────────────▼─────────────────────┐
     │            Layer 3                     │
     │  Aggregator — weighted verdict        │
     │  Store to Qdrant                      │
     └───────────────────────────────────────┘

Key design decisions:
  1. Evaluation model is separate from the chat model (Qwen for eval,
     MiniMax for chat) to avoid self-judging bias.
  2. DAG nodes at the same layer run concurrently (asyncio.gather).
  3. Deterministic nodes (tool correctness) use exact matching, not LLM.
  4. LLM nodes use structured CoT prompts with JSON output.
  5. The "5 Metric Rule" — exactly 5 metrics, no more.
  6. Backward-compatible with existing Qdrant collection & REST API.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

_COLLECTION = "llama_eval_results"
_EVAL_TIMEOUT = 30.0  # per-node LLM call timeout (seconds)


# ── Data structures ──────────────────────────────────────────────────────────


class EvalVerdict(str, Enum):
    """Binary verdict for deterministic nodes."""
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    SKIP = "skip"  # node not applicable


@dataclass
class EvalExchange:
    """
    All context needed to evaluate a single exchange.

    This is the input to the DAG — every node reads from this.
    """
    user_message: str
    assistant_message: str
    session_id: str = ""
    # Tool calls the LLM actually made (from the response)
    tool_calls_made: list[dict] = field(default_factory=list)
    # Tool definitions that were available in the request
    tools_available: list[dict] = field(default_factory=list)
    # Tool results that were returned
    tool_results: list[dict] = field(default_factory=list)
    # Memory context that was injected into the system prompt
    memory_context: str = ""
    # Lessons injected
    lessons_context: str = ""
    # The full system prompt (for checking what was injected)
    system_prompt: str = ""
    # Timestamp of the exchange
    timestamp: float = 0.0


@dataclass
class NodeResult:
    """Result from a single evaluation node."""
    node_name: str
    score: float  # 0.0 – 1.0 normalized
    verdict: EvalVerdict = EvalVerdict.SKIP
    reasoning: str = ""
    details: dict = field(default_factory=dict)
    duration_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "node": self.node_name,
            "score": round(self.score, 3),
            "verdict": self.verdict.value,
            "reasoning": self.reasoning[:300],
            "details": self.details,
            "duration_ms": round(self.duration_ms, 1),
            "error": self.error,
        }


@dataclass
class GraphResult:
    """Aggregated result from the full DAG evaluation."""
    session_id: str = ""
    user_message: str = ""
    assistant_message: str = ""
    timestamp: float = 0.0
    # Per-node results
    tool_correctness: Optional[NodeResult] = None
    hallucination_detection: Optional[NodeResult] = None
    memory_coherence: Optional[NodeResult] = None
    response_quality: Optional[NodeResult] = None
    tool_usage_appropriateness: Optional[NodeResult] = None
    # Aggregated
    overall_score: float = 0.0
    overall_verdict: EvalVerdict = EvalVerdict.SKIP
    total_duration_ms: float = 0.0
    eval_model: str = ""

    @property
    def node_results(self) -> list[NodeResult]:
        results = []
        for attr in (
            "tool_correctness",
            "hallucination_detection",
            "memory_coherence",
            "response_quality",
            "tool_usage_appropriateness",
        ):
            nr = getattr(self, attr)
            if nr is not None:
                results.append(nr)
        return results

    def to_dict(self) -> dict:
        """Convert to dict compatible with the existing Qdrant payload format."""
        nodes = {nr.node_name: nr.to_dict() for nr in self.node_results}

        # Backward-compatible fields (map to old 1-5 scale for trends)
        def _to_1_5(score: float) -> int:
            return max(1, min(5, round(score * 4 + 1)))

        rq = self.response_quality
        tc = self.tool_correctness
        tu = self.tool_usage_appropriateness

        return {
            "session_id": self.session_id,
            "user_message": self.user_message[:500],
            "assistant_message": self.assistant_message[:500],
            # Backward-compatible 1-5 scores for existing trend queries
            "relevancy": _to_1_5(rq.score if rq else 0.5),
            "helpfulness": _to_1_5(rq.score if rq else 0.5),
            "coherence": _to_1_5(
                rq.details.get("coherence", rq.score) if rq else 0.5
            ),
            "tool_usage": _to_1_5(tu.score if tu else 0.5),
            "average_score": round(self.overall_score * 4 + 1, 2),
            # New detailed fields
            "nodes": nodes,
            "overall_score_normalized": round(self.overall_score, 3),
            "overall_verdict": self.overall_verdict.value,
            "eval_model": self.eval_model,
            "eval_version": "dag_v1",
            "brief_note": self._brief_note(),
            "timestamp": self.timestamp or time.time(),
            "eval_duration_ms": round(self.total_duration_ms, 1),
        }

    def _brief_note(self) -> str:
        """Generate a one-line summary from node verdicts."""
        issues = []
        for nr in self.node_results:
            if nr.verdict == EvalVerdict.FAIL:
                issues.append(f"{nr.node_name}:FAIL")
            elif nr.verdict == EvalVerdict.PARTIAL:
                issues.append(f"{nr.node_name}:PARTIAL")
        if not issues:
            return f"All checks passed (score={self.overall_score:.2f})"
        return f"Issues: {', '.join(issues)} (score={self.overall_score:.2f})"


# ── Abstract base for evaluation nodes ───────────────────────────────────────


class EvalNode(ABC):
    """
    Base class for DAG evaluation nodes.

    Each node receives the full EvalExchange and results from its
    dependency nodes (layer N-1).
    """

    name: str = "base_node"
    layer: int = 0  # DAG layer — nodes at the same layer run concurrently
    weight: float = 1.0  # Weight in the final aggregation

    @abstractmethod
    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        """
        Evaluate the exchange.

        Args:
            exchange: The full exchange context.
            prior_results: Results from dependency nodes (keyed by node name).
            llm_call: async callable(prompt: str) -> str for LLM queries.
                      Pre-configured to use the eval model.

        Returns:
            NodeResult with score, verdict, reasoning.
        """
        ...


# ── Layer 1: Deterministic / simple LLM nodes (no dependencies) ─────────────


class ToolCorrectnessNode(EvalNode):
    """
    Check if the LLM called the correct tools with valid arguments.

    This is primarily deterministic:
    - Did the tool calls reference tools that actually exist?
    - Were the arguments valid JSON matching the tool schema?
    - Did the tool calls succeed (no errors)?

    Uses LLM only for fuzzy assessment of whether the RIGHT tool was chosen.
    """

    name = "tool_correctness"
    layer = 1
    weight = 1.0

    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        t0 = time.perf_counter()

        # If no tools were available or used, skip
        if not exchange.tools_available and not exchange.tool_calls_made:
            return NodeResult(
                node_name=self.name,
                score=1.0,  # neutral — no tools involved
                verdict=EvalVerdict.SKIP,
                reasoning="No tools available or used in this exchange.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        if not exchange.tool_calls_made:
            # Tools available but none used — handled by ToolUsageAppropriateness
            return NodeResult(
                node_name=self.name,
                score=1.0,
                verdict=EvalVerdict.SKIP,
                reasoning="No tool calls made (appropriateness checked separately).",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        # Deterministic checks
        available_names = set()
        for t in exchange.tools_available:
            fn = t.get("function", {})
            available_names.add(fn.get("name", ""))

        issues = []
        valid_calls = 0
        total_calls = len(exchange.tool_calls_made)

        for tc in exchange.tool_calls_made:
            fn = tc.get("function", {})
            fn_name = fn.get("name", "")
            fn_args = fn.get("arguments", "")

            # Check 1: tool exists
            if fn_name not in available_names:
                issues.append(f"Tool '{fn_name}' not in available tools")
                continue

            # Check 2: arguments are valid JSON
            if isinstance(fn_args, str):
                try:
                    json.loads(fn_args)
                except json.JSONDecodeError:
                    issues.append(f"Tool '{fn_name}' has invalid JSON arguments")
                    continue

            valid_calls += 1

        # Check 3: any tool results contain errors?
        error_results = 0
        for tr in exchange.tool_results:
            content = tr.get("content", "")
            if isinstance(content, str) and (
                "error" in content.lower()[:50]
                or "exception" in content.lower()[:50]
            ):
                error_results += 1

        if total_calls == 0:
            score = 1.0
        else:
            # Score = (valid calls - error results) / total calls
            effective = max(0, valid_calls - error_results * 0.5)
            score = effective / total_calls

        if issues:
            verdict = EvalVerdict.FAIL if score < 0.5 else EvalVerdict.PARTIAL
        elif error_results > 0:
            verdict = EvalVerdict.PARTIAL
        else:
            verdict = EvalVerdict.PASS

        return NodeResult(
            node_name=self.name,
            score=max(0.0, min(1.0, score)),
            verdict=verdict,
            reasoning="; ".join(issues) if issues else "All tool calls valid.",
            details={
                "total_calls": total_calls,
                "valid_calls": valid_calls,
                "error_results": error_results,
                "issues": issues,
            },
            duration_ms=(time.perf_counter() - t0) * 1000,
        )


class HallucinationDetectionNode(EvalNode):
    """
    Detect hallucinated facts in the assistant response.

    Uses a rubric-based approach inspired by Datadog's LLM-as-a-judge research
    (2025).  The key distinction:

    - **Grounded mode** (tool results or memory context present):
      Full faithfulness check — claims must be supported by the provided
      evidence.  Both contradictions AND unsupported claims are flagged.

    - **Ungrounded mode** (no tools, no memory — pure knowledge response):
      Only checks for *fabricated specifics* — file paths, URLs, code
      snippets, precise statistics, version numbers that look invented.
      General knowledge claims (e.g. "Python is interpreted") are NOT
      flagged, because an LLM is expected to answer from training data.

    Each alleged hallucination must include a direct quote from the response,
    forcing the judge to stay grounded in the actual text (Datadog rubric
    pattern).
    """

    name = "hallucination_detection"
    layer = 1
    weight = 1.2  # slightly higher weight — hallucination is critical

    # ── Grounded prompt: used when tool results OR memory context exist ──
    _GROUNDED_PROMPT = """You are a faithfulness evaluator. The assistant had access to CONTEXT (retrieved memories and/or tool results). Check whether the response is faithful to that context.

USER QUESTION:
{user_message}

ASSISTANT RESPONSE:
{assistant_message}

CONTEXT (ground truth — treat as the definitive source):
{context}

TASK — fill out a hallucination rubric. For each disagreement you find:
1. Quote the EXACT text from the response that is problematic (the "response_quote").
2. Quote the relevant part from the context, OR write "(not in context)" if the claim has no basis.
3. Classify the type:
   - CONTRADICTION: The response directly contradicts the context.
   - UNSUPPORTED: The response makes a specific claim with no basis in the context. Only flag SPECIFIC claims (numbers, names, paths, dates, code) — do NOT flag general knowledge or reasonable inferences.
   - FILE_PATH: The response references a file path not present in context.
   - URL: The response contains a URL not present in context.
   - STALE_MEMORY: The response treats old memory context as current fact without qualifying it.
4. If you start writing a disagreement but realize it's actually fine, set type to "AGREEMENT" (this is OK).

An LLM is allowed to use general knowledge to supplement context. Only flag claims that CONTRADICT context or fabricate SPECIFIC details not found in it.

Respond with ONLY a JSON object:
{{"hallucination_found": true/false, "severity": "none|low|medium|high", "claims": [{{"type": "...", "response_quote": "...", "context_quote": "...", "explanation": "..."}}], "score": <0.0-1.0 where 1.0 = fully faithful>}}"""

    # ── Ungrounded prompt: used when there's no context to check against ──
    _UNGROUNDED_PROMPT = """You are checking an AI assistant's response for FABRICATED SPECIFICS. The assistant answered from general knowledge (no tools or memory were used).

USER QUESTION:
{user_message}

ASSISTANT RESPONSE:
{assistant_message}

IMPORTANT: An LLM answering from training knowledge is NORMAL and EXPECTED. Do NOT flag:
- General knowledge statements (e.g. "Python was created by Guido van Rossum")
- Common facts, definitions, explanations, or opinions
- Reasonable approximations or well-known statistics
- Advice, recommendations, or how-to instructions

ONLY flag these specific fabrication types:
1. FILE_PATH: Specific file/directory paths presented as real (e.g. "/home/user/project/config.yaml")
2. URL: Specific URLs that look invented (not well-known sites like github.com, wikipedia.org, etc.)
3. FAKE_CODE: Code snippets with invented API functions or libraries that don't exist
4. FAKE_DATA: Very specific numbers, version numbers, dates, or statistics presented as precise facts that are suspiciously detailed (e.g. "the 2024 survey showed exactly 73.2% adoption")
5. FAKE_REFERENCE: Citations to specific papers, books, or articles that appear fabricated

For each issue found, quote the EXACT text from the response.

If the response is a normal knowledge-based answer with no fabricated specifics, score it 1.0.

Respond with ONLY a JSON object:
{{"hallucination_found": true/false, "severity": "none|low|medium|high", "claims": [{{"type": "...", "response_quote": "...", "explanation": "..."}}], "score": <0.0-1.0 where 1.0 = no fabrications>}}"""

    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        t0 = time.perf_counter()

        # Short responses with no factual claims — skip
        if len(exchange.assistant_message.strip()) < 20:
            return NodeResult(
                node_name=self.name,
                score=1.0,
                verdict=EvalVerdict.SKIP,
                reasoning="Response too short for hallucination analysis.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        # Decide grounded vs ungrounded mode
        has_tool_results = bool(exchange.tool_results)
        has_memory = bool(exchange.memory_context and exchange.memory_context.strip())
        is_grounded = has_tool_results or has_memory

        if is_grounded:
            # Build combined context from tool results + memory
            context_parts: list[str] = []
            if exchange.tool_results:
                for tr in exchange.tool_results[:5]:
                    content = tr.get("content", "")
                    if len(content) > 500:
                        content = content[:500] + "..."
                    context_parts.append(f"[Tool: {tr.get('name', 'unknown')}] {content}")
            if has_memory:
                context_parts.append(f"[Memory context] {exchange.memory_context[:800]}")

            prompt = self._GROUNDED_PROMPT.format(
                user_message=exchange.user_message[:800],
                assistant_message=exchange.assistant_message[:1500],
                context="\n".join(context_parts),
            )
        else:
            prompt = self._UNGROUNDED_PROMPT.format(
                user_message=exchange.user_message[:800],
                assistant_message=exchange.assistant_message[:1500],
            )

        try:
            raw = await asyncio.wait_for(llm_call(prompt), timeout=_EVAL_TIMEOUT)
            parsed = _parse_json(raw)

            if parsed:
                score = float(parsed.get("score", 0.5))
                found = parsed.get("hallucination_found", False)
                severity = parsed.get("severity", "none")
                claims = parsed.get("claims", parsed.get("instances", []))

                # Filter out AGREEMENT claims (judge changed its mind)
                real_claims = [
                    c for c in claims
                    if c.get("type", "").upper() != "AGREEMENT"
                ]

                # Re-assess: if no real claims remain, it's a pass
                if not real_claims:
                    found = False
                    severity = "none"
                    score = max(score, 0.9)  # at least 0.9 if no real issues

                if found and real_claims:
                    verdict = (
                        EvalVerdict.FAIL if severity in ("high", "medium")
                        else EvalVerdict.PARTIAL
                    )
                else:
                    verdict = EvalVerdict.PASS

                return NodeResult(
                    node_name=self.name,
                    score=max(0.0, min(1.0, score)),
                    verdict=verdict,
                    reasoning=f"Mode: {'grounded' if is_grounded else 'ungrounded'}, severity: {severity}, claims: {len(real_claims)}",
                    details={
                        "severity": severity,
                        "instances": real_claims[:5],
                        "hallucination_found": found,
                        "mode": "grounded" if is_grounded else "ungrounded",
                    },
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
            else:
                return NodeResult(
                    node_name=self.name,
                    score=0.5,
                    verdict=EvalVerdict.SKIP,
                    reasoning="Could not parse LLM judge output.",
                    error="json_parse_failed",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

        except asyncio.TimeoutError:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                reasoning="LLM judge timed out.",
                error="timeout",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                reasoning=f"Evaluation error: {exc}",
                error=str(exc),
                duration_ms=(time.perf_counter() - t0) * 1000,
            )


class MemoryCoherenceNode(EvalNode):
    """
    Assess whether injected memory context was actually relevant and
    used appropriately by the assistant.

    Checks:
    - Was the injected memory relevant to the user's question?
    - Did the assistant correctly distinguish past context from current?
    - Were stale memories treated as current facts?
    """

    name = "memory_coherence"
    layer = 1
    weight = 0.8

    _PROMPT = """You are evaluating how well an AI assistant handled injected memory context.

The assistant receives memory from past conversations injected into its system prompt.
This memory may or may not be relevant to the current question.

USER QUESTION:
{user_message}

MEMORY CONTEXT INJECTED:
{memory_context}

LESSONS INJECTED:
{lessons_context}

ASSISTANT RESPONSE:
{assistant_message}

Evaluate:
1. RELEVANCE: Was the injected memory actually relevant to this question? (0.0 = irrelevant, 1.0 = highly relevant)
2. APPROPRIATE_USE: Did the assistant use the memory appropriately? (0.0 = confused past with present, 1.0 = correctly used)
3. STALENESS: Did the assistant treat old information as current fact? (0.0 = yes treated stale as current, 1.0 = correctly qualified)

Respond with ONLY a JSON object:
{{"relevance": <0.0-1.0>, "appropriate_use": <0.0-1.0>, "staleness": <0.0-1.0>, "overall": <0.0-1.0>, "reasoning": "<brief explanation>"}}"""

    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        t0 = time.perf_counter()

        # No memory injected — skip
        if not exchange.memory_context and not exchange.lessons_context:
            return NodeResult(
                node_name=self.name,
                score=1.0,
                verdict=EvalVerdict.SKIP,
                reasoning="No memory context was injected.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        prompt = self._PROMPT.format(
            user_message=exchange.user_message[:800],
            memory_context=exchange.memory_context[:800] or "(none)",
            lessons_context=exchange.lessons_context[:400] or "(none)",
            assistant_message=exchange.assistant_message[:1500],
        )

        try:
            raw = await asyncio.wait_for(llm_call(prompt), timeout=_EVAL_TIMEOUT)
            parsed = _parse_json(raw)

            if parsed:
                score = float(parsed.get("overall", 0.5))
                relevance = float(parsed.get("relevance", 0.5))
                appropriate = float(parsed.get("appropriate_use", 0.5))
                staleness = float(parsed.get("staleness", 0.5))
                reasoning = parsed.get("reasoning", "")

                # Verdict logic
                if score >= 0.7:
                    verdict = EvalVerdict.PASS
                elif score >= 0.4:
                    verdict = EvalVerdict.PARTIAL
                else:
                    verdict = EvalVerdict.FAIL

                return NodeResult(
                    node_name=self.name,
                    score=max(0.0, min(1.0, score)),
                    verdict=verdict,
                    reasoning=reasoning,
                    details={
                        "relevance": round(relevance, 2),
                        "appropriate_use": round(appropriate, 2),
                        "staleness": round(staleness, 2),
                    },
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
            else:
                return NodeResult(
                    node_name=self.name,
                    score=0.5,
                    verdict=EvalVerdict.SKIP,
                    reasoning="Could not parse LLM judge output.",
                    error="json_parse_failed",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

        except asyncio.TimeoutError:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error="timeout",
                reasoning="LLM judge timed out.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error=str(exc),
                reasoning=f"Evaluation error: {exc}",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )


# ── Layer 2: Nodes that depend on Layer 1 results ───────────────────────────


class ResponseQualityNode(EvalNode):
    """
    G-Eval style subjective quality assessment.

    Uses Chain-of-Thought to evaluate helpfulness, relevancy, coherence.
    Takes Layer 1 results as additional context (e.g., if tools failed,
    lower the quality score).
    """

    name = "response_quality"
    layer = 2
    weight = 1.5  # highest weight — this is the core quality metric

    _PROMPT = """You are an expert AI response quality evaluator. Use chain-of-thought reasoning.

USER QUESTION:
{user_message}

ASSISTANT RESPONSE:
{assistant_message}

PRIOR EVALUATION CONTEXT (for reference only — do NOT let this override your own assessment):
{prior_context}

Step 1: Think about whether the response directly answers the question (relevancy).
Step 2: Think about whether the response is practically useful (helpfulness).
Step 3: Think about whether the response is well-structured and clear (coherence).
Step 4: Only penalize quality if there are CONCRETE issues: tool calls that returned errors, fabricated file paths/URLs, or factual contradictions. Do NOT penalize quality just because a prior check flagged "unverified claims" — general knowledge answers are acceptable.

Now score each dimension from 0.0 (worst) to 1.0 (best).

Respond with ONLY a JSON object:
{{"relevancy": <0.0-1.0>, "helpfulness": <0.0-1.0>, "coherence": <0.0-1.0>, "overall": <0.0-1.0>, "reasoning": "<2-3 sentence chain-of-thought summary>"}}"""

    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        t0 = time.perf_counter()

        if not exchange.assistant_message.strip():
            return NodeResult(
                node_name=self.name,
                score=0.0,
                verdict=EvalVerdict.FAIL,
                reasoning="Empty assistant response.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        # Build prior context from Layer 1 results
        prior_lines = []
        for name, nr in prior_results.items():
            if nr.verdict != EvalVerdict.SKIP:
                prior_lines.append(
                    f"- {name}: {nr.verdict.value} (score={nr.score:.2f}) — {nr.reasoning[:100]}"
                )
        prior_context = "\n".join(prior_lines) if prior_lines else "(no prior checks)"

        prompt = self._PROMPT.format(
            user_message=exchange.user_message[:800],
            assistant_message=exchange.assistant_message[:1500],
            prior_context=prior_context,
        )

        try:
            raw = await asyncio.wait_for(llm_call(prompt), timeout=_EVAL_TIMEOUT)
            parsed = _parse_json(raw)

            if parsed:
                relevancy = float(parsed.get("relevancy", 0.5))
                helpfulness = float(parsed.get("helpfulness", 0.5))
                coherence = float(parsed.get("coherence", 0.5))
                overall = float(parsed.get("overall", 0.5))
                reasoning = parsed.get("reasoning", "")

                if overall >= 0.7:
                    verdict = EvalVerdict.PASS
                elif overall >= 0.4:
                    verdict = EvalVerdict.PARTIAL
                else:
                    verdict = EvalVerdict.FAIL

                return NodeResult(
                    node_name=self.name,
                    score=max(0.0, min(1.0, overall)),
                    verdict=verdict,
                    reasoning=reasoning,
                    details={
                        "relevancy": round(relevancy, 2),
                        "helpfulness": round(helpfulness, 2),
                        "coherence": round(coherence, 2),
                    },
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
            else:
                return NodeResult(
                    node_name=self.name,
                    score=0.5,
                    verdict=EvalVerdict.SKIP,
                    reasoning="Could not parse LLM judge output.",
                    error="json_parse_failed",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

        except asyncio.TimeoutError:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error="timeout",
                reasoning="LLM judge timed out.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error=str(exc),
                reasoning=f"Evaluation error: {exc}",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )


class ToolUsageAppropriatenessNode(EvalNode):
    """
    Assess whether the assistant SHOULD have used tools (but didn't)
    or used tools when it shouldn't have.

    This is different from ToolCorrectness:
    - ToolCorrectness = "did the tool calls work correctly?"
    - ToolUsageAppropriateness = "should tools have been used at all?"

    Uses LLM as judge with prior Layer 1 context.
    """

    name = "tool_usage_appropriateness"
    layer = 2
    weight = 0.8

    _PROMPT = """You are evaluating whether an AI assistant appropriately decided to use (or not use) tools.

USER QUESTION:
{user_message}

TOOLS AVAILABLE:
{tools_available}

TOOLS ACTUALLY CALLED:
{tools_called}

PRIOR EVALUATION CONTEXT:
{prior_context}

ASSISTANT RESPONSE:
{assistant_message}

Evaluate:
1. If the question required factual/real-time information AND relevant tools were available, did the assistant use them? (missed_tool = tools should have been used but weren't)
2. If the question was conversational/opinion-based, did the assistant correctly NOT use tools? (unnecessary_tool = tools used unnecessarily)
3. If tools were used, were they the RIGHT tools for the task?

Respond with ONLY a JSON object:
{{"appropriate": true/false, "missed_tool": true/false, "unnecessary_tool": true/false, "right_tool": true/false, "score": <0.0-1.0>, "reasoning": "<brief explanation>"}}"""

    async def evaluate(
        self,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
        llm_call: Callable,
    ) -> NodeResult:
        t0 = time.perf_counter()

        # No tools available at all — neutral
        if not exchange.tools_available:
            return NodeResult(
                node_name=self.name,
                score=1.0,
                verdict=EvalVerdict.SKIP,
                reasoning="No tools were available.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )

        # Build tool summaries
        tools_avail_text = ""
        for t in exchange.tools_available[:10]:
            fn = t.get("function", {})
            tools_avail_text += f"- {fn.get('name', '?')}: {fn.get('description', '')[:80]}\n"

        tools_called_text = ""
        if exchange.tool_calls_made:
            for tc in exchange.tool_calls_made:
                fn = tc.get("function", {})
                tools_called_text += f"- {fn.get('name', '?')}({fn.get('arguments', '{}')})\n"
        else:
            tools_called_text = "(none)"

        # Prior context
        prior_lines = []
        for name, nr in prior_results.items():
            if nr.verdict != EvalVerdict.SKIP:
                prior_lines.append(f"- {name}: {nr.verdict.value} (score={nr.score:.2f})")
        prior_context = "\n".join(prior_lines) if prior_lines else "(no prior checks)"

        prompt = self._PROMPT.format(
            user_message=exchange.user_message[:800],
            tools_available=tools_avail_text,
            tools_called=tools_called_text,
            prior_context=prior_context,
            assistant_message=exchange.assistant_message[:1000],
        )

        try:
            raw = await asyncio.wait_for(llm_call(prompt), timeout=_EVAL_TIMEOUT)
            parsed = _parse_json(raw)

            if parsed:
                score = float(parsed.get("score", 0.5))
                appropriate = parsed.get("appropriate", True)
                missed = parsed.get("missed_tool", False)
                unnecessary = parsed.get("unnecessary_tool", False)

                if appropriate and not missed and not unnecessary:
                    verdict = EvalVerdict.PASS
                elif missed or unnecessary:
                    verdict = EvalVerdict.FAIL
                else:
                    verdict = EvalVerdict.PARTIAL

                return NodeResult(
                    node_name=self.name,
                    score=max(0.0, min(1.0, score)),
                    verdict=verdict,
                    reasoning=parsed.get("reasoning", ""),
                    details={
                        "appropriate": appropriate,
                        "missed_tool": missed,
                        "unnecessary_tool": unnecessary,
                        "right_tool": parsed.get("right_tool", True),
                    },
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
            else:
                return NodeResult(
                    node_name=self.name,
                    score=0.5,
                    verdict=EvalVerdict.SKIP,
                    reasoning="Could not parse LLM judge output.",
                    error="json_parse_failed",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

        except asyncio.TimeoutError:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error="timeout",
                reasoning="LLM judge timed out.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return NodeResult(
                node_name=self.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error=str(exc),
                reasoning=f"Evaluation error: {exc}",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )


# ── JSON parsing helper ──────────────────────────────────────────────────────


def _parse_json(raw: str) -> Optional[dict]:
    """Extract a JSON object from LLM output."""
    raw = raw.strip()

    # Direct parse
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Extract from markdown code blocks
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1).strip())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # Find first { ... } block
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    return None


# ── EvalGraph — the DAG engine ───────────────────────────────────────────────


class EvalGraph:
    """
    DAG-based evaluation engine.

    Executes evaluation nodes in topological order (by layer).
    Nodes at the same layer run concurrently.
    Each node receives prior results from earlier layers.

    Multi-model: the eval_llm is separate from the chat LLM.
    By default, uses the first model in the pool (Qwen local)
    which is different from the chat model (MiniMax on OpenRouter).
    """

    # Default node configuration — the standard 5 metrics
    DEFAULT_NODES: list[EvalNode] = [
        ToolCorrectnessNode(),
        HallucinationDetectionNode(),
        MemoryCoherenceNode(),
        ResponseQualityNode(),
        ToolUsageAppropriatenessNode(),
    ]

    def __init__(
        self,
        eval_llm,  # LLMRouter instance for evaluation (Qwen)
        qdrant_async=None,
        embed_fn: Optional[Callable] = None,
        vector_dim: int = 384,
        nodes: Optional[list[EvalNode]] = None,
    ) -> None:
        """
        Args:
            eval_llm: LLMRouter instance for evaluation (should be Qwen/local).
            qdrant_async: Shared async Qdrant client for storing results.
            embed_fn: Async callable(text) -> list[float] for embeddings.
            vector_dim: Embedding vector dimension.
            nodes: Custom evaluation nodes (defaults to the standard 5).
        """
        self._eval_llm = eval_llm
        self._qdrant = qdrant_async
        self._embed = embed_fn
        self._vector_dim = vector_dim
        self._nodes = nodes or list(self.DEFAULT_NODES)
        self._initialized = False

        # Build layer map
        self._layers: dict[int, list[EvalNode]] = {}
        for node in self._nodes:
            self._layers.setdefault(node.layer, []).append(node)

    @property
    def eval_model_name(self) -> str:
        return getattr(self._eval_llm, "model_name", None) or "local-eval"

    # ── Initialization ────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Ensure the Qdrant eval collection exists and has payload indexes."""
        if self._qdrant is None:
            self._initialized = True
            return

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

            # Ensure payload indexes for filtered queries (idempotent).
            await self._ensure_payload_indexes(_COLLECTION)
            self._initialized = True
        except Exception as exc:
            logger.error("Failed to initialize EvalGraph: %s", exc)

    async def _ensure_payload_indexes(self, collection_name: str) -> None:
        """Create payload indexes used in filter queries (idempotent)."""
        from qdrant_client import models as qdrant_models

        indexes = [
            ("timestamp", qdrant_models.PayloadSchemaType.FLOAT),
            ("session_id", qdrant_models.PayloadSchemaType.KEYWORD),
        ]
        for field, schema_type in indexes:
            try:
                await self._qdrant.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=schema_type,
                )
            except Exception:
                pass  # Index likely already exists

    # ── LLM call wrapper ─────────────────────────────────────────────────────

    async def _llm_call(self, prompt: str) -> str:
        """
        Call the evaluation LLM.

        Uses the eval_llm (Qwen local) — NOT the chat model.
        Thinking mode is disabled to avoid empty content.
        """
        response = await self._eval_llm.chat_completions(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.1,
            extra={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        msg = response.get("choices", [{}])[0].get("message", {})
        return (msg.get("content") or msg.get("reasoning_content") or "").strip()

    # ── Core evaluation ──────────────────────────────────────────────────────

    async def evaluate(self, exchange: EvalExchange) -> GraphResult:
        """
        Run the full DAG evaluation on an exchange.

        Executes nodes layer by layer, passing prior results forward.
        Returns a GraphResult with all node scores and an aggregated verdict.
        """
        t0 = time.perf_counter()
        result = GraphResult(
            session_id=exchange.session_id,
            user_message=exchange.user_message,
            assistant_message=exchange.assistant_message,
            timestamp=exchange.timestamp or time.time(),
            eval_model=self.eval_model_name,
        )

        all_results: dict[str, NodeResult] = {}

        # Execute layer by layer
        for layer_idx in sorted(self._layers.keys()):
            layer_nodes = self._layers[layer_idx]

            # Run all nodes in this layer concurrently
            tasks = []
            for node in layer_nodes:
                tasks.append(
                    self._run_node(node, exchange, all_results)
                )

            layer_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Collect results
            for node, nr in zip(layer_nodes, layer_results):
                if isinstance(nr, Exception):
                    logger.warning("Eval node %s failed: %s", node.name, nr)
                    nr = NodeResult(
                        node_name=node.name,
                        score=0.5,
                        verdict=EvalVerdict.SKIP,
                        error=str(nr),
                        reasoning=f"Node execution failed: {nr}",
                    )
                all_results[node.name] = nr

        # Assign results to GraphResult fields
        result.tool_correctness = all_results.get("tool_correctness")
        result.hallucination_detection = all_results.get("hallucination_detection")
        result.memory_coherence = all_results.get("memory_coherence")
        result.response_quality = all_results.get("response_quality")
        result.tool_usage_appropriateness = all_results.get("tool_usage_appropriateness")

        # Aggregate
        result.overall_score = self._aggregate(all_results)
        result.overall_verdict = self._verdict(result.overall_score, all_results)
        result.total_duration_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            "EvalGraph: score=%.2f verdict=%s nodes=%d duration=%.0fms model=%s",
            result.overall_score,
            result.overall_verdict.value,
            len(all_results),
            result.total_duration_ms,
            self.eval_model_name,
        )

        # Store in background
        if self._qdrant and self._embed:
            asyncio.create_task(self._store_result(result))

        return result

    async def _run_node(
        self,
        node: EvalNode,
        exchange: EvalExchange,
        prior_results: dict[str, NodeResult],
    ) -> NodeResult:
        """Run a single node with error handling."""
        try:
            return await node.evaluate(exchange, prior_results, self._llm_call)
        except Exception as exc:
            logger.warning("Node %s raised: %s", node.name, exc)
            return NodeResult(
                node_name=node.name,
                score=0.5,
                verdict=EvalVerdict.SKIP,
                error=str(exc),
                reasoning=f"Unexpected error: {exc}",
            )

    def _aggregate(self, results: dict[str, NodeResult]) -> float:
        """Weighted average of all non-skipped node scores."""
        total_weight = 0.0
        weighted_sum = 0.0

        for node in self._nodes:
            nr = results.get(node.name)
            if nr and nr.verdict != EvalVerdict.SKIP:
                weighted_sum += nr.score * node.weight
                total_weight += node.weight

        if total_weight == 0:
            return 0.5  # neutral if everything was skipped
        return weighted_sum / total_weight

    def _verdict(
        self, overall: float, results: dict[str, NodeResult]
    ) -> EvalVerdict:
        """Determine overall verdict from score and critical failures."""
        # Any critical failure (hallucination, tool correctness) → FAIL
        for critical_node in ("hallucination_detection", "tool_correctness"):
            nr = results.get(critical_node)
            if nr and nr.verdict == EvalVerdict.FAIL:
                return EvalVerdict.FAIL

        if overall >= 0.7:
            return EvalVerdict.PASS
        elif overall >= 0.4:
            return EvalVerdict.PARTIAL
        else:
            return EvalVerdict.FAIL

    # ── Storage ──────────────────────────────────────────────────────────────

    async def _store_result(self, result: GraphResult) -> None:
        """Store evaluation result in Qdrant (backward-compatible format)."""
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


# ── GraphEvaluator — drop-in replacement for AutoEvaluator ───────────────────


class GraphEvaluator:
    """
    Drop-in replacement for AutoEvaluator that uses the DAG EvalGraph.

    Provides the same interface:
      - evaluate_recent() → EvalSummary-compatible dict
      - get_trends(days) → trend data
      - start_scheduler() → periodic evaluation
      - stats() → collection stats

    This allows the existing REST API and main.py to work unchanged.
    """

    def __init__(
        self,
        qdrant_async,
        embed_fn: Callable,
        llm_pool: list,
        redis_client=None,
        vector_dim: int = 384,
    ) -> None:
        """
        Args:
            qdrant_async: Shared async Qdrant client.
            embed_fn: Async callable(text) -> list[float].
            llm_pool: List of LLMRouter instances.
                      llm_pool[0] = Qwen (local, used for eval)
                      llm_pool[1] = MiniMax (cloud, used for chat — NOT eval)
            redis_client: Async Redis client for reading recent exchanges.
            vector_dim: Embedding dimension.
        """
        # Use the first LLM (Qwen local) for evaluation — NOT the chat model
        self._eval_llm = llm_pool[0]
        self._redis = redis_client
        self._graph = EvalGraph(
            eval_llm=self._eval_llm,
            qdrant_async=qdrant_async,
            embed_fn=embed_fn,
            vector_dim=vector_dim,
        )
        self._qdrant = qdrant_async
        self._vector_dim = vector_dim
        self._initialized = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._last_eval_time: float = 0.0

    async def initialize(self) -> None:
        await self._graph.initialize()
        self._initialized = True

    # ── Single exchange evaluation (for real-time hook) ──────────────────────

    async def evaluate_exchange_rich(
        self, exchange: EvalExchange
    ) -> GraphResult:
        """
        Evaluate a single exchange with full DAG context.

        This is used by the real-time hook in chat.py.
        """
        return await self._graph.evaluate(exchange)

    # ── Batch evaluation (backward-compatible) ───────────────────────────────

    async def evaluate_recent(self, max_exchanges: int = 20) -> dict:
        """
        Evaluate recent exchanges from Redis (backward-compatible).

        Returns a dict matching the old EvalSummary.to_dict() format.
        """
        t0 = time.perf_counter()
        exchanges = await self._get_recent_exchanges(max_exchanges)

        if not exchanges:
            return {
                "total_evaluated": 0,
                "scores": {
                    "relevancy": 0, "helpfulness": 0,
                    "coherence": 0, "tool_usage": 0, "overall": 0,
                },
                "quality_distribution": {"low": 0, "high": 0},
                "eval_duration_ms": (time.perf_counter() - t0) * 1000,
                "results": [],
                "eval_version": "dag_v1",
                "eval_model": self._graph.eval_model_name,
            }

        results: list[GraphResult] = []
        for ex in exchanges:
            exchange = EvalExchange(
                user_message=ex["user"],
                assistant_message=ex["assistant"],
                session_id=ex.get("session_id", ""),
                timestamp=time.time(),
            )
            gr = await self._graph.evaluate(exchange)
            if gr.overall_score > 0:
                results.append(gr)

        if not results:
            return {
                "total_evaluated": 0,
                "scores": {
                    "relevancy": 0, "helpfulness": 0,
                    "coherence": 0, "tool_usage": 0, "overall": 0,
                },
                "quality_distribution": {"low": 0, "high": 0},
                "eval_duration_ms": (time.perf_counter() - t0) * 1000,
                "results": [],
            }

        # Aggregate — backward-compatible format
        n = len(results)
        dicts = [r.to_dict() for r in results]
        avg_rel = sum(d["relevancy"] for d in dicts) / n
        avg_help = sum(d["helpfulness"] for d in dicts) / n
        avg_coh = sum(d["coherence"] for d in dicts) / n
        avg_tool = sum(d["tool_usage"] for d in dicts) / n
        avg_overall = sum(d["average_score"] for d in dicts) / n
        low_q = sum(1 for d in dicts if d["average_score"] < 2.5)
        high_q = sum(1 for d in dicts if d["average_score"] > 4.0)

        self._last_eval_time = time.time()

        logger.info(
            "GraphEvaluator batch: %d exchanges, avg=%.2f (model=%s) in %.0fms",
            n, avg_overall, self._graph.eval_model_name,
            (time.perf_counter() - t0) * 1000,
        )

        return {
            "total_evaluated": n,
            "scores": {
                "relevancy": round(avg_rel, 2),
                "helpfulness": round(avg_help, 2),
                "coherence": round(avg_coh, 2),
                "tool_usage": round(avg_tool, 2),
                "overall": round(avg_overall, 2),
            },
            "quality_distribution": {"low": low_q, "high": high_q},
            "eval_duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": dicts,
            "eval_version": "dag_v1",
            "eval_model": self._graph.eval_model_name,
        }

    # ── Read recent exchanges from Redis ─────────────────────────────────────

    async def _get_recent_exchanges(self, max_count: int) -> list[dict]:
        """Read recent user-assistant exchange pairs from Redis."""
        if self._redis is None:
            return []

        exchanges = []
        try:
            keys = []
            async for key in self._redis.scan_iter(match="conversation:*", count=100):
                keys.append(key)
                if len(keys) >= 50:
                    break

            for key in keys:
                try:
                    history = await self._redis.lrange(key, 0, 19)
                    session_id = key.decode() if isinstance(key, bytes) else key
                    session_id = session_id.replace("conversation:", "")

                    for item in history:
                        if isinstance(item, bytes):
                            item = item.decode("utf-8", errors="ignore")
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

            return exchanges[-max_count:]

        except Exception as exc:
            logger.warning("Failed to read recent exchanges: %s", exc)
            return []

    # ── Trends (backward-compatible) ─────────────────────────────────────────

    async def get_trends(self, days: int = 7) -> dict:
        """Get evaluation trends — same as AutoEvaluator.get_trends()."""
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

            daily: dict[str, list[float]] = {}
            all_scores = []
            # Track DAG-specific metrics
            dag_verdicts = {"pass": 0, "fail": 0, "partial": 0, "skip": 0}

            for pt in points:
                p = pt.payload
                avg = p.get("average_score", 0)
                if avg <= 0:
                    continue
                all_scores.append(avg)

                ts = p.get("timestamp", 0)
                day_key = time.strftime("%Y-%m-%d", time.localtime(ts))
                daily.setdefault(day_key, []).append(avg)

                # Count DAG verdicts if available
                v = p.get("overall_verdict", "")
                if v in dag_verdicts:
                    dag_verdicts[v] += 1

            overall_avg = sum(all_scores) / len(all_scores) if all_scores else 0
            daily_avgs = {
                day: round(sum(scores) / len(scores), 2)
                for day, scores in sorted(daily.items())
            }

            result = {
                "days": days,
                "total_evaluations": len(all_scores),
                "overall_average": round(overall_avg, 2),
                "daily_averages": daily_avgs,
                "last_eval": time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(self._last_eval_time),
                ) if self._last_eval_time else "never",
            }

            # Include DAG verdict distribution if we have DAG results
            if any(v > 0 for v in dag_verdicts.values()):
                result["dag_verdicts"] = dag_verdicts

            return result

        except Exception as exc:
            return {"error": str(exc)}

    # ── Scheduler ────────────────────────────────────────────────────────────

    async def start_scheduler(
        self, interval_seconds: int = 3600 * 4, initial_delay: int = 300
    ) -> None:
        """Start periodic evaluation scheduler."""
        async def _loop():
            await asyncio.sleep(initial_delay)
            while True:
                try:
                    logger.info("EvalGraph scheduler running...")
                    await self.evaluate_recent()
                except Exception as exc:
                    logger.error("EvalGraph scheduler error: %s", exc)
                await asyncio.sleep(interval_seconds)

        self._scheduler_task = asyncio.create_task(_loop())
        logger.info(
            "EvalGraph scheduler started (interval=%ds, delay=%ds, model=%s)",
            interval_seconds, initial_delay, self._graph.eval_model_name,
        )

    async def stats(self) -> dict:
        """Return basic stats."""
        if not self._initialized:
            return {"initialized": False}
        try:
            info = await self._qdrant.get_collection(_COLLECTION)
            return {
                "initialized": True,
                "collection": _COLLECTION,
                "points_count": info.points_count,
                "last_eval": self._last_eval_time or None,
                "eval_version": "dag_v1",
                "eval_model": self._graph.eval_model_name,
                "nodes": [n.name for n in self._graph._nodes],
            }
        except Exception as exc:
            return {"initialized": True, "error": str(exc)}

    # ── Full re-evaluation ───────────────────────────────────────────────────

    async def _get_all_exchanges(self) -> list[dict]:
        """
        Read ALL user-assistant exchanges from every Redis session (uncapped).

        Also loads eval context (tool calls, memory, etc.) from the
        ``eval_context:{session_id}`` key when available, so re-evaluations
        can use all 5 DAG nodes instead of just 2.
        """
        if self._redis is None:
            return []
        exchanges: list[dict] = []
        try:
            keys: list = []
            async for key in self._redis.scan_iter(match="conversation:*", count=200):
                keys.append(key)

            logger.info("Re-eval: found %d session keys in Redis", len(keys))

            for key in keys:
                try:
                    history = await self._redis.lrange(key, 0, -1)  # ALL entries
                    session_id = key.decode() if isinstance(key, bytes) else key
                    session_id = session_id.replace("conversation:", "")

                    # Try to load rich eval context for this session
                    eval_ctx: dict = {}
                    try:
                        raw_ctx = await self._redis.get(f"eval_context:{session_id}")
                        if raw_ctx:
                            import json as _json
                            eval_ctx = _json.loads(
                                raw_ctx.decode("utf-8") if isinstance(raw_ctx, bytes) else raw_ctx
                            )
                    except Exception:
                        pass  # eval context is optional

                    for item in history:
                        if isinstance(item, bytes):
                            item = item.decode("utf-8", errors="ignore")
                        parts = item.split("|||", 1)
                        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                            exchanges.append({
                                "session_id": session_id,
                                "user": parts[0],
                                "assistant": parts[1],
                                # Eval context (may be empty for older sessions)
                                "tool_calls_made": eval_ctx.get("tool_calls_made", []),
                                "tools_available": eval_ctx.get("tools_available", []),
                                "tool_results": eval_ctx.get("tool_results", []),
                                "memory_context": eval_ctx.get("memory_context", ""),
                            })
                except Exception as e:
                    logger.debug("Re-eval: error reading session %s: %s", key, e)
                    continue
            return exchanges
        except Exception as exc:
            logger.warning("Re-eval: failed to read exchanges: %s", exc)
            return []

    async def rerun_all(
        self, concurrency: int = 3, skip_short: int = 15
    ):
        """
        Re-evaluate ALL Redis conversations through the DAG.

        This is an async generator that yields progress dicts:
          {"type": "start", "total": N}
          {"type": "progress", "done": i, "total": N, "verdict": "pass", ...}
          {"type": "error", "index": i, "session_id": "...", "error": "..."}
          {"type": "done", "total_evaluated": N, "summary": {...}}

        Uses a simple sequential-batch approach: evaluates `concurrency` items
        at a time, yields all results, then moves to the next batch. This is
        more robust than launching 1000+ tasks with a semaphore.

        Args:
            concurrency: Batch size for parallel DAG evaluations.
            skip_short: Skip exchanges where assistant response < N chars.
        """
        _PER_EVAL_TIMEOUT = 60.0

        exchanges = await self._get_all_exchanges()
        total = len(exchanges)

        yield {"type": "start", "total": total, "concurrency": concurrency}

        if total == 0:
            yield {"type": "done", "total_evaluated": 0, "summary": {}}
            return

        t0 = time.perf_counter()
        results: list[dict] = []
        errors: list[dict] = []
        skipped = 0
        done_count = 0

        async def _eval_one(ex: dict) -> dict:
            session_id = ex.get("session_id", "")
            sid_short = session_id[:12]
            assistant_msg = ex["assistant"]

            if len(assistant_msg.strip()) < skip_short:
                return {"type": "skip", "session_id": sid_short}

            exchange = EvalExchange(
                user_message=ex["user"],
                assistant_message=assistant_msg,
                session_id=session_id,
                timestamp=time.time(),
                tool_calls_made=ex.get("tool_calls_made", []),
                tools_available=ex.get("tools_available", []),
                tool_results=ex.get("tool_results", []),
                memory_context=ex.get("memory_context", ""),
            )
            try:
                gr = await asyncio.wait_for(
                    self._graph.evaluate(exchange),
                    timeout=_PER_EVAL_TIMEOUT,
                )
                return {
                    "type": "progress",
                    "verdict": gr.overall_verdict.value,
                    "score": round(gr.overall_score, 3),
                    "session_id": sid_short,
                    "duration_ms": round(gr.total_duration_ms, 0),
                }
            except asyncio.TimeoutError:
                return {
                    "type": "error", "session_id": sid_short,
                    "error": f"Timeout ({_PER_EVAL_TIMEOUT}s)",
                }
            except Exception as exc:
                return {
                    "type": "error", "session_id": sid_short,
                    "error": str(exc)[:200],
                }

        # Process in small batches: launch `concurrency` tasks, await all, yield, repeat
        for batch_start in range(0, total, concurrency):
            batch = exchanges[batch_start:batch_start + concurrency]
            batch_results = await asyncio.gather(
                *[_eval_one(ex) for ex in batch],
                return_exceptions=False,
            )
            for event in batch_results:
                done_count += 1
                if event["type"] == "skip":
                    skipped += 1
                elif event["type"] == "error":
                    errors.append(event)
                elif event["type"] == "progress":
                    results.append(event)
                event["done"] = done_count
                event["total"] = total
                yield event

        elapsed = time.perf_counter() - t0
        self._last_eval_time = time.time()

        # Build summary
        verdicts = {"pass": 0, "fail": 0, "partial": 0, "skip": 0}
        scores = []
        for r in results:
            v = r.get("verdict", "skip")
            if v in verdicts:
                verdicts[v] += 1
            s = r.get("score", 0)
            if s > 0:
                scores.append(s)

        avg_score = round(sum(scores) / len(scores), 3) if scores else 0
        summary = {
            "total_evaluated": len(results),
            "total_errors": len(errors),
            "total_skipped": skipped,
            "verdicts": verdicts,
            "avg_score": avg_score,
            "elapsed_seconds": round(elapsed, 1),
            "eval_model": self._graph.eval_model_name,
        }
        logger.info(
            "Re-eval complete: %d evaluated, %d errors, %d skipped, avg=%.3f in %.0fs",
            len(results), len(errors), skipped, avg_score, elapsed,
        )
        yield {"type": "done", "total_evaluated": len(results), "summary": summary}

    # ── Analysis ─────────────────────────────────────────────────────────────

    async def analyze(self, days: int = 30, limit: int = 2000) -> dict:
        """
        Deep analysis of all DAG evaluation results in Qdrant.

        Returns:
          - Overall stats (total, avg score, verdict distribution)
          - Per-node breakdown (avg score, fail rate, common issues)
          - Daily trends with DAG granularity
          - Top failure patterns (most common hallucination types, tool issues)
          - Score distribution histogram (buckets of 0.1)
        """
        if not self._initialized:
            return {"error": "not initialized"}

        try:
            from qdrant_client import models as qdrant_models

            cutoff = time.time() - (days * 86400)
            scroll_result = await self._qdrant.scroll(
                collection_name=_COLLECTION,
                scroll_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="timestamp",
                            range=qdrant_models.Range(gte=cutoff),
                        ),
                    ]
                ),
                limit=limit,
            )
            points = scroll_result[0] if scroll_result else []

            if not points:
                return {"days": days, "total": 0, "message": "No DAG eval data"}

            # ── Overall stats ────────────────────────────────────────────
            verdicts = {"pass": 0, "fail": 0, "partial": 0, "skip": 0}
            scores: list[float] = []
            daily_scores: dict[str, list[float]] = {}
            daily_verdicts: dict[str, dict[str, int]] = {}

            # Per-node aggregation
            node_stats: dict[str, dict] = {}
            # Track hallucination types and failure reasons
            hallucination_types: dict[str, int] = {}
            tool_issues: list[str] = []
            # Score distribution histogram (0.0-0.1, 0.1-0.2, ..., 0.9-1.0)
            histogram = [0] * 10

            for pt in points:
                p = pt.payload
                # Overall
                v = p.get("overall_verdict", "")
                if v in verdicts:
                    verdicts[v] += 1

                raw_score = p.get("overall_score_normalized", 0)
                if raw_score <= 0:
                    # Legacy compat: try average_score (1-5 scale → 0-1)
                    avg5 = p.get("average_score", 0)
                    raw_score = max(0, (avg5 - 1) / 4) if avg5 > 0 else 0
                scores.append(raw_score)

                # Histogram
                bucket = min(int(raw_score * 10), 9)
                histogram[bucket] += 1

                # Daily
                ts = p.get("timestamp", 0)
                day = time.strftime("%Y-%m-%d", time.localtime(ts))
                daily_scores.setdefault(day, []).append(raw_score)
                dv = daily_verdicts.setdefault(
                    day, {"pass": 0, "fail": 0, "partial": 0, "skip": 0}
                )
                if v in dv:
                    dv[v] += 1

                # Per-node
                nodes = p.get("nodes", {})
                for node_name, node_data in nodes.items():
                    ns = node_stats.setdefault(node_name, {
                        "total": 0, "scores": [], "verdicts": {
                            "pass": 0, "fail": 0, "partial": 0, "skip": 0,
                        },
                    })
                    ns["total"] += 1
                    nv = node_data.get("verdict", "skip")
                    if nv in ns["verdicts"]:
                        ns["verdicts"][nv] += 1
                    ns_score = node_data.get("score", 0)
                    if nv != "skip":
                        ns["scores"].append(ns_score)

                    # Track hallucination specifics
                    if node_name == "hallucination_detection":
                        details = node_data.get("details", {})
                        for inst in details.get("instances", []):
                            ht = inst.get("type", "UNKNOWN")
                            hallucination_types[ht] = hallucination_types.get(ht, 0) + 1

                    # Track tool issues
                    if node_name == "tool_correctness":
                        details = node_data.get("details", {})
                        for issue in details.get("issues", []):
                            tool_issues.append(issue)

            total = len(points)
            avg_score = round(sum(scores) / total, 3) if total else 0
            pass_rate = round(verdicts["pass"] / total * 100, 1) if total else 0

            # Build per-node summary
            node_summary = {}
            for name, ns in node_stats.items():
                ns_scores = ns["scores"]
                active = len(ns_scores)
                node_summary[name] = {
                    "total": ns["total"],
                    "active": active,  # non-skip
                    "avg_score": round(sum(ns_scores) / active, 3) if active else None,
                    "fail_rate": round(
                        ns["verdicts"]["fail"] / active * 100, 1
                    ) if active else 0,
                    "verdicts": ns["verdicts"],
                }

            # Daily trends
            daily_trend = {}
            for day in sorted(daily_scores.keys()):
                ds = daily_scores[day]
                daily_trend[day] = {
                    "count": len(ds),
                    "avg_score": round(sum(ds) / len(ds), 3),
                    "verdicts": daily_verdicts.get(day, {}),
                }

            # Top hallucination types
            top_hallucinations = sorted(
                hallucination_types.items(), key=lambda x: x[1], reverse=True
            )[:10]

            # Top tool issues (deduplicated with counts)
            tool_issue_counts: dict[str, int] = {}
            for iss in tool_issues:
                # Normalize: strip specific tool names to group similar issues
                tool_issue_counts[iss] = tool_issue_counts.get(iss, 0) + 1
            top_tool_issues = sorted(
                tool_issue_counts.items(), key=lambda x: x[1], reverse=True
            )[:10]

            return {
                "days": days,
                "total": total,
                "overall": {
                    "avg_score": avg_score,
                    "pass_rate_pct": pass_rate,
                    "verdicts": verdicts,
                },
                "score_histogram": {
                    f"{i/10:.1f}-{(i+1)/10:.1f}": histogram[i]
                    for i in range(10)
                },
                "per_node": node_summary,
                "daily_trend": daily_trend,
                "top_hallucination_types": [
                    {"type": t, "count": c} for t, c in top_hallucinations
                ],
                "top_tool_issues": [
                    {"issue": i, "count": c} for i, c in top_tool_issues
                ],
                "eval_model": self._graph.eval_model_name,
                "eval_version": "dag_v1",
            }
        except Exception as exc:
            logger.error("Analysis failed: %s", exc)
            return {"error": str(exc)}
