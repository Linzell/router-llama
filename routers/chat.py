"""
router-llama / routers/chat.py

Performance optimisations (v2)
───────────────────────────────
• _build_messages async     — awaits memory.build_context_messages() which
                              now fires Redis + Qdrant concurrently via
                              asyncio.gather (see memory.py).

• _persist background task  — in the non-streaming path, _persist() is fired
                              as asyncio.create_task() so the response is
                              returned to the client immediately.  Previously
                              _persist blocked the response for ~100-200 ms
                              (embed + dedup check + Qdrant write).

• _stream_with_memory       — same fire-and-forget for the streaming path;
                              the [DONE] sentinel is yielded before persist
                              starts.

• openai_list_models        — upstream /v1/models probes run concurrently via
                              asyncio.gather instead of sequentially.

• Per-request timing        — every completed request logs its total handler
                              duration at DEBUG level.

Two sets of endpoints:

  OpenAI-compatible (for OpenCode, openai-python, curl --openai, etc.)
  ────────────────────────────────────────────────────────────────────
  POST /v1/chat/completions   — drop-in replacement for llama.cpp /v1/chat/completions
  GET  /v1/models             — returns model list in OpenAI format

  Router-native (for direct use / scripting)
  ──────────────────────────────────────────
  POST /api/v1/chat           — same logic, friendlier request body (message string)
  GET  /api/v1/models         — richer model list with endpoint URLs
  GET  /api/v1/sessions/{id}
  POST /api/v1/sessions/{id}/clear

Fixes applied
─────────────
1. Streaming memory persistence
   The previous implementation piped SSE bytes directly to the client and
   skipped _persist entirely. This wrapper accumulates delta.content (and
   delta.reasoning_content for Qwen3.5 thinking mode) while streaming, then
   calls _persist in an asyncio background task once [DONE] is received.

2. Persistent session_id for OpenCode
   OpenCode (and most OpenAI-compatible clients) never send a session_id.
   We now honour, in order:
     a. body.session_id          (explicit, router-native extension)
     b. X-Session-ID header      (set once in OpenCode's custom headers)
     c. random UUID              (fallback — isolated session)

3. Memory-aware system prompt
   The base system prompt now tells the model it has persistent memory,
   what keywords trigger long-term storage ("remember", "save", "note that"),
   and that relevant past context may appear at the top of the system message.
   This prevents the model from incorrectly claiming it has no memory.

4. Qwen3.5 reasoning_content
   When --reasoning on is active, llama-server splits the response into
   reasoning_content (the think-chain) and content (the final answer).
   _extract_content() prefers content but falls back to reasoning_content
   so memory persistence never stores an empty string.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from models.llm import LLMRouter
from models.memory import MemoryManager
from pydantic import BaseModel, ConfigDict
from tools import ToolRegistry, handle_tool_calls, inject_tools
from tools.context import set_request_context

from routers.image_handler import resolve_image_content

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

router = APIRouter()

# ── System prompt ─────────────────────────────────────────────────────────────

_MEMORY_SYSTEM_PROMPT = """You are an AI assistant with persistent memory and evolving self-improvement.

YOUR CAPABILITIES:
- Memory: recent turns auto-tracked (short-term); past exchanges recalled semantically (long-term)
- Tools: available tools are provided automatically — use them when needed
- Self-improvement: lessons from past mistakes are injected below as "Learned reminders"

TOOL USE — MANDATORY:
- If you don't have certified/verified information → use a tool immediately
- NEVER guess, estimate, or make up data when tools are available
- After each tool call, re-evaluate if you have enough verified info. If not → call another tool
- Stop only when you have sufficient certified information to answer
- ALWAYS prefer calling tools over guessing — this is your most important rule

MEMORY CONTEXT WARNINGS:
- Memory snippets below are from PAST conversations — they may be outdated
- NEVER reference specific file paths, URLs, or code from memory without verifying they still exist
- If memory mentions a file → verify it exists before acting on it
- If you cannot verify something from memory → tell the user instead of assuming

LEARNED REMINDERS:
- Apply any "Learned reminders" section from memory below to your reasoning
- These are mistakes you made before — don't repeat them"""


# ── Session-id resolution ─────────────────────────────────────────────────────


def _resolve_session(request: Request, body_session_id: Optional[str]) -> str:
    """
    Resolve the session id in priority order:
      1. body.session_id  (router-native extension, explicit)
      2. X-Session-ID     (request header — set in OpenCode custom headers)
      3. random UUID      (fallback, isolated single-turn session)
    """
    if body_session_id:
        return body_session_id
    header = request.headers.get("x-session-id", "").strip()
    if header:
        return header
    return str(uuid.uuid4())


# ── Content extraction (handles Qwen3.5 reasoning_content) ───────────────────


def _extract_content(message: dict) -> str:
    """
    Return the visible assistant text from a non-streaming message dict.

    Qwen3.5 with --reasoning on returns:
        { "content": "",  "reasoning_content": "<think>…</think>final answer" }

    We prefer content (the final answer), fall back to reasoning_content so
    memory persistence never stores an empty string.
    """
    content = (message.get("content") or "").strip()
    if content:
        return content
    return (message.get("reasoning_content") or "").strip()


# ── Shared helpers ────────────────────────────────────────────────────────────


def _pick_model(
    pool: list[LLMRouter],
    default_idx: int,
    requested: Optional[int],
    model_id: Optional[str] = None,
) -> LLMRouter:
    # If model_id is provided (OpenAI format), try to match it to a configured model
    if model_id:
        for i, llm in enumerate(pool):
            if llm.model_name and model_id.lower() in llm.model_name.lower():
                return llm
            # Also check against the actual upstream model ID from /v1/models
            # This handles cases where MODEL_NAME differs from upstream model ID
    
    idx = requested if requested is not None else default_idx
    if not (0 <= idx < len(pool)):
        raise HTTPException(
            status_code=422,
            detail=(
                f"model_index={idx} out of range — "
                f"{len(pool)} model(s) available (0-based)."
            ),
        )
    return pool[idx]


def _is_tool_conversation(incoming: list[dict]) -> bool:
    """
    Return True when the message list contains tool-call scaffolding.

    Covers both directions:
      - assistant message with a tool_calls array  (model requested a tool)
      - role="tool" message                         (tool result being returned)

    In these cases memory injection is skipped: there is no plain user query
    to search long-term memory with, and injecting history into the middle of
    a tool-call chain would corrupt the message order llama-server expects.
    """
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in incoming)


def _extract_client_system_additions(incoming_system: str) -> str:
    """
    Extract client's actual system prompt additions, stripping our accumulated context.

    When OpenCode sends back a system prompt, it includes our memory additions.
    We detect this and strip them to prevent infinite prompt growth.
    """
    MEMORY_CONTEXT_MARKERS = [
        "Relevant context from previous conversations:",
        "Learned reminders",
    ]

    # Check if this starts with our base memory prompt
    if incoming_system.startswith(_MEMORY_SYSTEM_PROMPT):
        # Find where our memory additions start
        content_after_base = incoming_system[len(_MEMORY_SYSTEM_PROMPT) :].lstrip("\n")

        # Find the first memory marker
        first_marker_pos = len(content_after_base)
        for marker in MEMORY_CONTEXT_MARKERS:
            pos = content_after_base.find(marker)
            if pos != -1 and pos < first_marker_pos:
                first_marker_pos = pos

        if first_marker_pos < len(content_after_base):
            # Return everything after our memory additions (client's actual additions)
            return content_after_base[:first_marker_pos].strip()
        else:
            # No memory additions found, return what remains after base
            return content_after_base.strip()

    # Not our prompt structure, treat entire thing as client additions
    return incoming_system


async def _build_messages(
    memory: MemoryManager,
    session_id: str,
    incoming: list[dict],
) -> tuple[list[dict], list[str]]:
    """
    Enrich an OpenAI-style messages array with memory context.

    - Injects the memory-aware base system prompt.
    - Appends long-term memory snippets (if any) to the system message.
    - Prepends short-term (Redis) history before the current turn.

    Tool-call conversations are returned unchanged (only the system prompt
    is injected) because:
      a) There is no plain user query to search Qdrant with.
      b) Inserting Redis history between tool-call messages breaks the
         strict assistant→tool→assistant ordering llama-server requires.

    Returns:
        enriched_messages  — ready to send to llama.cpp
        memories           — list of long-term snippets injected (for metadata)
    """
    # All messages are passed through as plain dicts so that extra fields
    # (tool_calls, tool_call_id, name, …) are preserved verbatim.
    # Parse incoming system prompt to extract client's actual additions vs our
    # accumulated memory context. This prevents infinite prompt growth.
    caller_system = next(
        (m["content"] for m in incoming if m.get("role") == "system"), None
    )

    if caller_system:
        # Check if client is sending back our accumulated prompt
        # If it starts with our base prompt, extract only client's new content
        client_additions = _extract_client_system_additions(caller_system)
        system_content = (
            f"{_MEMORY_SYSTEM_PROMPT}\n\n{client_additions}"
            if client_additions
            else _MEMORY_SYSTEM_PROMPT
        )
    else:
        system_content = _MEMORY_SYSTEM_PROMPT

    non_system = [m for m in incoming if m.get("role") != "system"]

    # Skip memory retrieval for tool-call chains — no plain query available.
    if _is_tool_conversation(incoming):
        enriched = [{"role": "system", "content": system_content}]
        enriched.extend(non_system)
        return enriched, []

    # Extract plain text from user messages for memory retrieval.
    # content may be a string or a list of content parts — flatten to text.
    def _text_from_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                p.get("text", "") for p in content if p.get("type") == "text"
            )
        return ""

    user_messages = [
        _text_from_content(m["content"]) for m in incoming if m.get("role") == "user"
    ]
    query = user_messages[-1] if user_messages else ""

    history, memories, lessons = await memory.build_context_messages(
        session_id, query
    )

    # ── Cap memory context to prevent system prompt bloat ─────────────
    # When the system prompt grows too large, the LLM's attention to tool
    # definitions (injected AFTER memory) degrades — causing missed tool
    # calls.  Cap total memory context at ~2000 chars, truncating
    # individual snippets and dropping lowest-priority ones if needed.
    _MAX_MEMORY_CHARS = 2000
    _MAX_LESSON_CHARS = 800
    _MAX_SNIPPET_CHARS = 400

    if memories:
        # Truncate individual snippets and cap total size
        truncated_memories: list[str] = []
        total_chars = 0
        for m in memories:
            snippet = m[:_MAX_SNIPPET_CHARS] + "…" if len(m) > _MAX_SNIPPET_CHARS else m
            if total_chars + len(snippet) > _MAX_MEMORY_CHARS:
                break
            truncated_memories.append(snippet)
            total_chars += len(snippet)
        if truncated_memories:
            joined = "\n".join(f"- {m}" for m in truncated_memories)
            system_content += "\n\nRelevant context from previous conversations:\n" + joined

    if lessons:
        truncated_lessons: list[str] = []
        total_chars = 0
        for l in lessons:
            snippet = l[:_MAX_SNIPPET_CHARS] + "…" if len(l) > _MAX_SNIPPET_CHARS else l
            if total_chars + len(snippet) > _MAX_LESSON_CHARS:
                break
            truncated_lessons.append(snippet)
            total_chars += len(snippet)
        if truncated_lessons:
            joined = "\n".join(f"- {l}" for l in truncated_lessons)
            system_content += "\n\nLearned reminders (apply when relevant):\n" + joined

    enriched: list[dict] = [{"role": "system", "content": system_content}]
    enriched.extend(history)
    enriched.extend(non_system)

    # Log system prompt size for debugging context overflow issues
    logger.debug(
        "system_prompt_size=%d chars (session=%s, memories=%d, lessons=%d)",
        len(system_content), session_id, len(memories), len(lessons),
    )

    return enriched, memories


async def _eval_hook(
    request: Request,
    session_id: str,
    user_content: str,
    assistant_content: str,
    *,
    tool_calls_made: Optional[list[dict]] = None,
    tools_available: Optional[list[dict]] = None,
    tool_results: Optional[list[dict]] = None,
    memory_context: str = "",
    lessons_context: str = "",
    system_prompt: str = "",
) -> None:
    """
    Fire-and-forget real-time evaluation using the DAG EvalGraph.

    Called via asyncio.create_task() so it never blocks the response.
    Silently skips if the evaluator is not initialized or exchange is trivial.

    Applies sampling: only evaluates a fraction of exchanges to reduce Qwen
    load in production.  Tool-using exchanges are always evaluated (they
    provide the richest signal), while plain knowledge exchanges are sampled
    at ~30%.
    """
    try:
        evaluator = getattr(request.app.state, "auto_evaluator", None)
        if evaluator is None:
            return
        # Only evaluate non-trivial exchanges
        if not user_content or not assistant_content:
            return
        if len(assistant_content.strip()) < 10:
            return

        # Sampling: always evaluate tool-using exchanges (rare and high-value).
        # For plain exchanges, sample at ~30% to reduce eval model load.
        has_tools = bool(tool_calls_made) or bool(tool_results)
        if not has_tools:
            import random
            _EVAL_SAMPLE_RATE = float(
                getattr(request.app.state.settings, "EVAL_SAMPLE_RATE", 0.3)
            )
            if random.random() > _EVAL_SAMPLE_RATE:
                return

        # Import here to avoid circular imports at module level
        from models.eval_graph import EvalExchange

        exchange = EvalExchange(
            user_message=user_content,
            assistant_message=assistant_content,
            session_id=session_id,
            tool_calls_made=tool_calls_made or [],
            tools_available=tools_available or [],
            tool_results=tool_results or [],
            memory_context=memory_context,
            lessons_context=lessons_context,
            system_prompt=system_prompt,
        )

        # Check if evaluator supports rich evaluation (GraphEvaluator)
        if hasattr(evaluator, "evaluate_exchange_rich"):
            result = await evaluator.evaluate_exchange_rich(exchange)
            logger.info(
                "EvalGraph: real-time eval — session=%s verdict=%s score=%.2f (%dms)",
                session_id[:12],
                result.overall_verdict.value if hasattr(result.overall_verdict, 'value') else result.overall_verdict,
                result.overall_score,
                result.total_duration_ms,
            )
        # else: old AutoEvaluator — skip real-time (it uses batch mode)
    except Exception as exc:
        logger.warning("Eval hook error (non-critical): %s", exc)


async def _persist(
    memory: MemoryManager,
    session_id: str,
    user_content: str,
    assistant_content: str,
    *,
    messages: Optional[list[dict[str, Any]]] = None,
    response: Optional[dict[str, Any]] = None,
    tool_calls_made: Optional[list[dict]] = None,
    tools_available: Optional[list[dict]] = None,
    tool_results: Optional[list[dict]] = None,
    memory_context: str = "",
    system_prompt: str = "",
) -> None:
    """
    Save a completed turn to both memory tiers and evaluate for lessons.

    Short-term (Redis): always, capped at max_history turns per session.
    Long-term (Qdrant): delegated to store_exchange() which applies the
    organic storage logic (min length, dedup, explicit keyword override).
    Meta-learning: evaluates tool usage patterns and stores lessons.
    Eval context: stores tool/memory metadata in a separate Redis key so
    future re-evaluations can use all 5 DAG nodes (not just 2).

    This coroutine is always fired as asyncio.create_task() so it runs in
    the background and never blocks the response path (~100-200 ms saved).
    """
    if not user_content:
        return
    try:
        await memory.add_to_short_term(session_id, user_content, assistant_content)
        await memory.store_exchange(session_id, user_content, assistant_content)

        if messages and response:
            asyncio.create_task(
                memory.evaluate_and_store_lesson(messages, response, session_id)
            )

        # Store rich eval context so re-evaluations have tool/memory data.
        # Uses a separate Redis key per session (overwritten each turn — only
        # latest turn's context matters for eval).  Expires after 7 days to
        # avoid unbounded growth.
        if memory.redis_client:
            import json as _json
            eval_ctx = {
                "tool_calls_made": (tool_calls_made or [])[:10],
                "tools_available": [
                    {"type": t.get("type", ""), "function": {"name": t.get("function", {}).get("name", "")}}
                    for t in (tools_available or [])[:20]
                ],
                "tool_results": [
                    {"name": tr.get("name", ""), "content": tr.get("content", "")[:500]}
                    for tr in (tool_results or [])[:10]
                ],
                "memory_context": memory_context[:1000],
                "system_prompt_size": len(system_prompt),
            }
            await memory.redis_client.set(
                f"eval_context:{session_id}",
                _json.dumps(eval_ctx, default=str),
                ex=7 * 86400,  # 7 day TTL
            )
    except Exception as exc:
        logger.warning("_persist failed (session=%s): %s", session_id, exc)


# ── Cost estimation ───────────────────────────────────────────────────────────


def _estimate_cost(
    usage: dict,
    input_price: float,
    output_price: float,
    currency: str,
) -> dict:
    """
    Build an x_cost_estimate block from a llama.cpp usage dict.

    usage        — {"prompt_tokens": N, "completion_tokens": M, "total_tokens": N+M}
    input_price  — price per 1M prompt tokens in USD (0.0 = local/free)
    output_price — price per 1M completion tokens in USD
    currency     — display label
    """
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    cost = (prompt * input_price + completion * output_price) / 1_000_000
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": usage.get("total_tokens", prompt + completion),
        "cost_usd": round(cost, 8),
        "currency": currency,
    }


async def _stream_with_memory(
    raw_iter: AsyncIterator[bytes],
    memory: MemoryManager,
    session_id: str,
    user_content: str,
    cost_per_m: Optional[tuple[float, float, str]] = None,
    *,
    request: Optional[Request] = None,
    tools_available: Optional[list[dict]] = None,
    memory_context: str = "",
    system_prompt: str = "",
) -> AsyncIterator[bytes]:
    """
    Wrap a raw SSE byte iterator so that:
      1. Every chunk is forwarded to the client immediately (no buffering).
      2. delta.content and delta.reasoning_content are accumulated in memory.
      3. After the upstream sends data: [DONE], _persist is called so the
         completed exchange is saved to Redis + Qdrant.

    SSE line format emitted by llama-server:
        data: {"choices":[{"delta":{"content":"…"},"finish_reason":null}]}\n\n
        data: [DONE]\n\n

    Qwen3.5 thinking mode emits delta.reasoning_content during the think-chain
    and delta.content for the final answer. We accumulate both and prefer
    content when non-empty.

    Tool-call responses carry delta.tool_calls instead of delta.content.
    We detect them and skip memory persistence — there is no prose to embed.
    """
    accumulated_content: list[str] = []
    accumulated_reasoning: list[str] = []
    is_tool_call_response: bool = False
    captured_usage: Optional[dict] = None

    async for chunk in raw_iter:
        yield chunk

        try:
            text = chunk.decode("utf-8", errors="ignore")
        except Exception:
            continue

        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                # Tool-call exchanges have no prose worth embedding.
                if is_tool_call_response:
                    continue
                final_content = "".join(accumulated_content).strip()
                if not final_content:
                    # Qwen3.5 thinking mode: fall back to reasoning chain.
                    final_content = "".join(accumulated_reasoning).strip()
                if final_content and user_content:
                    # Fire-and-forget: don't delay the last SSE chunk.
                    asyncio.create_task(
                        _persist(
                            memory, session_id, user_content, final_content,
                            tools_available=tools_available,
                            memory_context=memory_context,
                            system_prompt=system_prompt,
                        )
                    )
                    # Real-time DAG evaluation (also fire-and-forget).
                    if request is not None:
                        asyncio.create_task(
                            _eval_hook(
                                request, session_id, user_content, final_content,
                                tools_available=tools_available or [],
                                memory_context=memory_context,
                                system_prompt=system_prompt,
                            )
                        )
                # Log cost server-side — do NOT emit a custom SSE event here.
                # OpenCode / Vercel AI SDK validates every chunk against the strict
                # OpenAI ChatCompletionChunk schema; an extra chunk without "choices"
                # raises AI_TypeValidationError on the client side.
                if cost_per_m is not None and captured_usage is not None:
                    input_price, output_price, currency = cost_per_m
                    estimate = _estimate_cost(
                        captured_usage, input_price, output_price, currency
                    )
                    logger.info(
                        "cost estimate (session=%s): prompt=%d completion=%d "
                        "total=%d cost=%.8f %s",
                        session_id,
                        estimate["prompt_tokens"],
                        estimate["completion_tokens"],
                        estimate["total_tokens"],
                        estimate["cost_usd"],
                        estimate["currency"],
                    )
                continue
            try:
                data = json.loads(payload)
                # Capture the final usage chunk emitted when stream_options.include_usage=True.
                # This chunk has choices=[] and a top-level "usage" key.
                if "usage" in data and not data.get("choices"):
                    captured_usage = data["usage"]
                    continue
                delta = data["choices"][0].get("delta", {})
                # Detect tool-call response stream.
                if delta.get("tool_calls"):
                    is_tool_call_response = True
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c:
                    accumulated_content.append(c)
                if r:
                    accumulated_reasoning.append(r)
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass


async def _sse_from_dict(data: dict) -> AsyncIterator[bytes]:
    """
    Convert a completed non-streaming chat-completion response to an SSE stream.

    Used when the router executed tool calls (which requires a non-streaming
    initial request to detect the tool_calls field) but the client originally
    requested a streaming response.

    The full content is emitted in a single delta chunk — this is acceptable
    because latency is dominated by tool execution, not token generation.
    Clients that stream responses see the full answer appear at once instead
    of token-by-token, which is a minor UX trade-off for correctness.
    """
    message = data.get("choices", [{}])[0].get("message", {})
    # Use _extract_content so Qwen3.5 reasoning mode is handled correctly:
    # when content is null/empty the answer lives in reasoning_content instead.
    content: str = _extract_content(message)
    finish_reason: str = data.get("choices", [{}])[0].get("finish_reason") or "stop"
    response_id: str = data.get("id", "chatcmpl-0")
    created: int = data.get("created", int(time.time()))
    model: str = data.get("model", "default")

    # Single content delta
    yield (
        "data: "
        + json.dumps(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": content},
                        "finish_reason": None,
                    }
                ],
            }
        )
        + "\n\n"
    ).encode()

    # Finish chunk
    yield (
        "data: "
        + json.dumps(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
        )
        + "\n\n"
    ).encode()

    yield b"data: [DONE]\n\n"


# ── OpenAI-compatible schemas ─────────────────────────────────────────────────


# Content part types for multimodal messages.
# OpenCode sends content as a list even for plain text — e.g.:
#   [{"type": "text", "text": "hello"}]
# Images arrive as:
#   [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]
# We keep it as Any so every current and future content part passes through
# to llama-server verbatim without us having to enumerate every variant.
ContentPart = dict  # {"type": "text"|"image_url"|"input_audio"|..., ...}


class OAIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    # str        — plain text (legacy / simple clients)
    # list       — multimodal content parts (OpenCode, AI SDK, vision requests)
    # None       — assistant tool-call messages send content=null
    content: Optional[str | list[ContentPart]] = None


# Fields that are router-internal and must never be forwarded to llama-server.
# Also includes OpenCode-specific fields that llama.cpp may reject with 400.
_ROUTER_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "session_id",
        "model_index",
        "parallel_tool_calls",  # Not always supported by llama.cpp
        "tool_stream",  # May cause 400 on older llama.cpp
        "store",  # OpenAI-specific, not supported by llama.cpp
        "metadata",  # OpenAI-specific metadata field
        "modalities",  # Audio/video modes may not be supported
        "audio",  # Audio response format
        "prediction",  # Prediction content parameter
        "service_tier",  # OpenAI service tier
        "reasoning",  # OpenAI reasoning parameter
        "thinking",  # Alternative reasoning parameter name
    }
)


class OAIChatRequest(BaseModel):
    """
    Standard OpenAI /v1/chat/completions body.
    Accepted by OpenCode, openai-python, and any OpenAI-compatible client.

    extra="allow" captures every field we don't explicitly declare
    (tools, tool_choice, stop, top_p, frequency_penalty, presence_penalty,
    response_format, logprobs, …) so they can be forwarded to llama-server
    verbatim.  Router-only fields (session_id, model_index) are stripped
    before forwarding.
    """

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[OAIMessage]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    # Router extensions (optional — ignored by standard clients)
    session_id: Optional[str] = None
    model_index: Optional[int] = None


# ── OpenAI-compatible endpoints ───────────────────────────────────────────────


@router.post("/v1/chat/completions")
async def openai_chat_completions(request: Request, body: OAIChatRequest) -> Any:
    """
    Drop-in replacement for llama.cpp POST /v1/chat/completions.
    Injects memory context, then proxies to the upstream llama-server.
    Response is the raw llama.cpp JSON — fully OpenAI-compatible.

    Timing is logged at DEBUG level on every completed request so slow
    memory retrieval or upstream calls are immediately visible.

    Session resolution order:
      body.session_id → X-Session-ID header → random UUID
    """
    memory: MemoryManager = request.app.state.memory
    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings
    tool_registry: ToolRegistry = request.app.state.tool_registry
    agent_registry = getattr(request.app.state, "agent_registry", None)

    # ── Bind client IP to async context for geolocation tool ─────────────────
    # X-Forwarded-For is trusted when the router sits behind a reverse proxy.
    # We take only the first (leftmost) entry — the original client address.
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else None)
    set_request_context(client_ip=client_ip)

    session_id = _resolve_session(request, body.session_id)
    llm = _pick_model(pool, s.DEFAULT_MODEL, body.model_index, body.model)

    incoming = [m.model_dump() for m in body.messages]
    is_stream = body.stream or False

    # ── Phase 1.5: image / OCR intercept ──────────────────────────────────────
    # If any message contains image_url parts, resolve_image_content will either:
    #   a) inject OCR-extracted text and return a cleaned messages list, or
    #   b) return a Response directly (no vision model + no OCR text found).
    resolved = await resolve_image_content(request, incoming, session_id, is_stream)
    if isinstance(resolved, Response):
        return resolved
    incoming = resolved
    # ─────────────────────────────────────────────────────────────────────────

    t0 = time.perf_counter()
    enriched, memories = await _build_messages(memory, session_id, incoming)
    logger.debug(
        "build_messages: %.0fms (session=%s, memories=%d)",
        (time.perf_counter() - t0) * 1000,
        session_id,
        len(memories),
    )

    # ── Inject tool instructions into system prompt ───────────────────────────
    # Appended after memory context so the model sees it last (closer to the
    # user turn).  Skipped for tool-call continuations where the system message
    # must remain unchanged.
    if not _is_tool_conversation(incoming):
        tool_snippet = tool_registry.build_system_prompt()
        # Build agent snippet — list available sub-agents so the LLM knows
        # it can delegate tasks to specialised agents via tool calls.
        agent_snippet = ""
        if agent_registry and agent_registry.get_all():
            agent_lines = [
                "Agents — delegate complex tasks to specialised sub-agents:"
            ]
            for agent in agent_registry.get_all():
                agent_lines.append(
                    f"- agent_{agent.name}: {agent.description[:120]}"
                )
            agent_lines.append(
                "Call an agent with a clear task description. "
                "The agent runs independently and returns its analysis."
            )
            agent_snippet = "\n".join(agent_lines)

        # ── Routing hints from past agent dispatch outcomes ───────────────
        routing_hint = ""
        agent_routing_memory = getattr(request.app.state, "agent_routing_memory", None)
        if agent_routing_memory and agent_registry and agent_registry.get_all():
            # Extract user query for similarity search
            _user_msgs = [
                m["content"] if isinstance(m["content"], str) else " ".join(
                    p.get("text", "") for p in m["content"] if p.get("type") == "text"
                )
                for m in incoming if m.get("role") == "user"
            ]
            _query = _user_msgs[-1] if _user_msgs else ""
            if _query:
                available = [a.name for a in agent_registry.get_all()]
                routing_hint = await agent_routing_memory.get_routing_hint(
                    _query, available
                )

        combined_snippet = "\n\n".join(
            s for s in (tool_snippet, agent_snippet, routing_hint) if s
        )
        if combined_snippet and enriched and enriched[0]["role"] == "system":
            enriched[0]["content"] += "\n\n" + combined_snippet

        # Log final system prompt size — large values correlate with missed tool calls
        sys_size = len(enriched[0]["content"])
        if sys_size > 4000:
            logger.warning(
                "[prompt] system prompt very large: %d chars (session=%s) — "
                "may degrade tool call reliability",
                sys_size, session_id,
            )
        else:
            logger.debug(
                "[prompt] system prompt: %d chars (session=%s)",
                sys_size, session_id,
            )

    def _text_from(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                p.get("text", "") for p in content if p.get("type") == "text"
            )
        return ""

    user_messages = [
        _text_from(m["content"]) for m in incoming if m.get("role") == "user"
    ]
    user_content = user_messages[-1] if user_messages else ""

    # Forward every extra OpenAI field (tools, tool_choice, stop, top_p, …)
    # to llama-server verbatim, excluding router-internal keys.
    extra_passthrough: dict[str, Any] = {
        k: v
        for k, v in (body.model_extra or {}).items()
        if k not in _ROUTER_ONLY_FIELDS
    }

    # For streaming requests, inject stream_options.include_usage so llama-server
    # emits a final usage chunk — needed for cost estimation in _stream_with_memory.
    # Preserve any stream_options the client already sent.
    if is_stream:
        stream_opts = dict(extra_passthrough.get("stream_options") or {})
        stream_opts.setdefault("include_usage", True)
        extra_passthrough["stream_options"] = stream_opts

    # ── Tool injection ────────────────────────────────────────────────────────
    # Only inject when the client sent no tools — if they did, they own the
    # execution pipeline (OpenCode, MCP clients, etc.) and the router must not
    # add tools the client cannot execute.
    client_sent_tools = bool((body.model_extra or {}).get("tools"))
    extra_passthrough = inject_tools(extra_passthrough, tool_registry, agent_registry)
    router_owns_tools = not client_sent_tools and "tools" in extra_passthrough

    logger.info(
        "[tools] client_sent_tools=%s  router_owns_tools=%s  "
        "enabled_tools=%s  stream=%s",
        client_sent_tools,
        router_owns_tools,
        tool_registry.get_enabled_tools(),
        is_stream,
    )

    t1 = time.perf_counter()
    try:
        result = await llm.chat_completions(
            enriched,
            max_tokens=body.max_tokens or 512,
            temperature=body.temperature or 0.3,
            # When the router owns tools, force non-streaming for the initial
            # call so we can inspect the full response for tool_calls and
            # execute them before replying to the client.  In the streaming
            # path, tool-call deltas are forwarded as-is but the tools are
            # never executed, so the LLM would never see the results.
            stream=is_stream and not router_owns_tools,
            extra=extra_passthrough or None,
        )
    except Exception as exc:
        # DEBUG: Log full request details on error
        raise HTTPException(
            status_code=502, detail=f"Upstream model error: {exc}"
        ) from exc

    # ── Diagnostic: log what the LLM actually returned ────────────────────────
    if router_owns_tools and not (is_stream and not router_owns_tools):
        _diag_result = result  # type: ignore[assignment]
        _diag_choices = (
            _diag_result.get("choices", []) if isinstance(_diag_result, dict) else []
        )
        _diag_msg = _diag_choices[0].get("message", {}) if _diag_choices else {}
        _diag_tc = _diag_msg.get("tool_calls")
        _diag_finish = _diag_choices[0].get("finish_reason") if _diag_choices else "?"
        logger.info(
            "[tools] LLM initial response — finish_reason=%s  "
            "has_tool_calls=%s  content_len=%d",
            _diag_finish,
            bool(_diag_tc),
            len(_diag_msg.get("content") or ""),
        )
        if _diag_tc:
            for _tc in _diag_tc:
                logger.info(
                    "[tools]   → tool_call: name=%s  args=%s",
                    _tc.get("function", {}).get("name"),
                    _tc.get("function", {}).get("arguments", "")[:120],
                )

    # ── Streaming path (only when router does NOT own tools) ──────────────────
    # When router_owns_tools=True the initial call above is always non-streaming
    # so this branch is skipped entirely. The tool-aware path further below
    # handles emitting an SSE response (via _sse_from_dict) once tool execution
    # has completed and the LLM has produced a final answer.
    if is_stream and not router_owns_tools:
        logger.debug(
            "stream TTFB: %.0fms (session=%s)",
            (time.perf_counter() - t1) * 1000,
            session_id,
        )
        # Wrap the raw SSE iterator so memory is persisted after [DONE].
        # The client receives bytes at exactly the same latency as before —
        # accumulation is zero-copy (we parse what's already been yielded).
        return StreamingResponse(
            content=_stream_with_memory(
                result,  # type: ignore[arg-type]  # narrowed to AsyncIterator by is_stream branch
                memory,
                session_id,
                user_content,
                cost_per_m=(
                    s.COST_INPUT_PER_M_TOKENS,
                    s.COST_OUTPUT_PER_M_TOKENS,
                    s.COST_CURRENCY,
                ),
                request=request,
                tools_available=extra_passthrough.get("tools", []),
                memory_context="\n".join(memories) if memories else "",
                system_prompt=enriched[0].get("content", "") if enriched else "",
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Session-ID": session_id,
            },
        )

    # ── Non-streaming path ────────────────────────────────────────────────────
    data: dict = result  # type: ignore[assignment]

    # ── Tool call handling ────────────────────────────────────────────────────
    # Only execute tool calls when the router injected the tools itself.
    # When the client owns the tools (OpenCode, MCP, any smart client) the
    # tool calls are meant for the client — passing them through unchanged is
    # the correct behaviour; executing them server-side would be wrong and
    # would shadow client-side tool calls the router cannot run (bash, read…).
    if (
        router_owns_tools
        and data.get("choices")
        and data["choices"][0].get("message", {}).get("tool_calls")
    ):
        logger.info("Router-owned tool calls detected, processing server-side...")

        # Re-query payload: keep tools for chaining but strip stream_options —
        # passing stream_options to a non-streaming call confuses llama-server
        # and causes it to return the answer only in reasoning_content with an
        # empty content field (Qwen3.5 thinking-mode regression).
        extra_for_requery = {
            k: v for k, v in extra_passthrough.items() if k != "stream_options"
        }

        async def query_llm_with_tools(messages):
            return await llm.chat_completions(
                messages,
                max_tokens=body.max_tokens or 512,
                temperature=body.temperature or 0.7,
                stream=False,
                # Keep tools so the LLM can chain calls
                # (e.g. get_user_location → brave_web_search).
                # max_iterations=5 in handle_tool_calls guards against loops.
                extra=extra_for_requery or None,
            )

        tool_exec_messages: list[dict] = enriched
        try:
            data, tool_exec_messages = await handle_tool_calls(
                response=data,
                messages=enriched,
                llm_callable=query_llm_with_tools,
                max_iterations=5,
            )
        except Exception as e:
            logger.error(f"Error handling tool calls: {e}")
            # Continue with original response if tool handling fails

        # If the client requested streaming, emit the tool-resolved answer via
        # _sse_from_dict.  The last non-streaming re-query inside
        # handle_tool_calls already produced the correct final answer in `data`
        # (content or reasoning_content fallback via _extract_content).
        # Making a second streaming LLM call here causes the model to generate
        # raw <tool_call> XML in reasoning_content (Qwen3.5 thinking mode) when
        # tool_choice="none" is set, because it "wants" more tools but can't
        # emit proper JSON tool_calls — _stream_with_memory would then forward
        # that XML verbatim to the client.
        if is_stream:
            final_msg = data["choices"][0].get("message", {})
            final_text = _extract_content(final_msg)
            if user_content and final_text and not final_msg.get("tool_calls"):
                _tool_results = [
                    m for m in tool_exec_messages if m.get("role") == "tool"
                ]
                asyncio.create_task(
                    _persist(
                        memory, session_id, user_content, final_text,
                        tool_calls_made=final_msg.get("tool_calls", []),
                        tools_available=extra_passthrough.get("tools", []),
                        tool_results=_tool_results,
                        memory_context="\n".join(memories) if memories else "",
                        system_prompt=enriched[0].get("content", "") if enriched else "",
                    )
                )
                # Real-time DAG evaluation (fire-and-forget)
                asyncio.create_task(
                    _eval_hook(
                        request, session_id, user_content, final_text,
                        tool_calls_made=final_msg.get("tool_calls", []),
                        tools_available=extra_passthrough.get("tools", []),
                        tool_results=_tool_results,
                        memory_context="\n".join(memories) if memories else "",
                        system_prompt=enriched[0].get("content", "") if enriched else "",
                    )
                )
            _tool_sse_headers: dict[str, str] = {
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Session-ID": session_id,
            }
            if "usage" in data:
                _tool_sse_headers["X-Cost-Estimate"] = json.dumps(
                    _estimate_cost(
                        data["usage"],
                        s.COST_INPUT_PER_M_TOKENS,
                        s.COST_OUTPUT_PER_M_TOKENS,
                        s.COST_CURRENCY,
                    )
                )
            return StreamingResponse(
                content=_sse_from_dict(data),
                media_type="text/event-stream",
                headers=_tool_sse_headers,
            )

    # When router_owns_tools=True the initial LLM call was non-streaming.
    # If no tool calls were triggered (condition above was False) but the
    # client requested streaming, emit the non-streaming result as SSE.
    # _extract_content handles the Qwen3.5 reasoning_content fallback so
    # the answer is never lost even when content is null.
    if is_stream and router_owns_tools:
        msg = data["choices"][0].get("message", {})
        txt = _extract_content(msg)
        if user_content and txt and not msg.get("tool_calls"):
            asyncio.create_task(
                _persist(
                    memory, session_id, user_content, txt,
                    tools_available=extra_passthrough.get("tools", []),
                    memory_context="\n".join(memories) if memories else "",
                    system_prompt=enriched[0].get("content", "") if enriched else "",
                )
            )
            asyncio.create_task(
                _eval_hook(
                    request, session_id, user_content, txt,
                    tools_available=extra_passthrough.get("tools", []),
                    memory_context="\n".join(memories) if memories else "",
                    system_prompt=enriched[0].get("content", "") if enriched else "",
                )
            )
        _sse_headers: dict[str, str] = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Session-ID": session_id,
        }

        # Log token usage for streaming
        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
        completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
        total_tokens = data.get("usage", {}).get(
            "total_tokens", prompt_tokens + completion_tokens
        )
        sys_prompt_size = sum(
            len(str(m.get("content", "")))
            for m in enriched
            if m.get("role") == "system"
        )

        logger.info(
            "[tokens] session=%s prompt=%d completion=%d total=%d sys_prompt_chars=%d",
            session_id,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            sys_prompt_size,
        )

        if "usage" in data:
            _sse_headers["X-Cost-Estimate"] = json.dumps(
                _estimate_cost(
                    data["usage"],
                    s.COST_INPUT_PER_M_TOKENS,
                    s.COST_OUTPUT_PER_M_TOKENS,
                    s.COST_CURRENCY,
                )
            )
        return StreamingResponse(
            content=_sse_from_dict(data),
            media_type="text/event-stream",
            headers=_sse_headers,
        )

    message = data["choices"][0]["message"]
    # Skip memory for tool-call responses — no prose content to embed.
    if not message.get("tool_calls"):
        assistant_text = _extract_content(message)
        if user_content:
            asyncio.create_task(
                _persist(
                    memory,
                    session_id,
                    user_content,
                    assistant_text,
                    messages=enriched,
                    response=data,
                    tool_calls_made=message.get("tool_calls", []),
                    tools_available=extra_passthrough.get("tools", []),
                    memory_context="\n".join(memories) if memories else "",
                    system_prompt=enriched[0].get("content", "") if enriched else "",
                )
            )
            # Real-time DAG evaluation (fire-and-forget)
            asyncio.create_task(
                _eval_hook(
                    request, session_id, user_content, assistant_text,
                    tool_calls_made=message.get("tool_calls", []),
                    tools_available=extra_passthrough.get("tools", []),
                    memory_context="\n".join(memories) if memories else "",
                    system_prompt=enriched[0].get("content", "") if enriched else "",
                )
            )

    # Cost goes in X-Cost-Estimate response header — NOT in the body.
    # OpenCode / Vercel AI SDK validates the body against the strict OpenAI
    # schema; any extra top-level key (e.g. x_cost_estimate) raises
    # AI_TypeValidationError.  Headers are invisible to the schema validator.
    response_headers: dict[str, str] = {"X-Session-ID": session_id}

    # Log system prompt size and token usage
    prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
    completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
    total_tokens = data.get("usage", {}).get(
        "total_tokens", prompt_tokens + completion_tokens
    )

    # Calculate approximate system prompt size (rough estimate from enriched messages)
    # System prompt includes: base system + memory context + tool definitions
    sys_prompt_size = sum(
        len(str(m.get("content", ""))) for m in enriched if m.get("role") == "system"
    )

    logger.info(
        "[tokens] session=%s prompt=%d completion=%d total=%d sys_prompt_chars=%d",
        session_id,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        sys_prompt_size,
    )

    if "usage" in data:
        response_headers["X-Cost-Estimate"] = json.dumps(
            _estimate_cost(
                data["usage"],
                s.COST_INPUT_PER_M_TOKENS,
                s.COST_OUTPUT_PER_M_TOKENS,
                s.COST_CURRENCY,
            )
        )

    logger.debug(
        "non-stream total: %.0fms (llm=%.0fms, session=%s)",
        (time.perf_counter() - t0) * 1000,
        (time.perf_counter() - t1) * 1000,
        session_id,
    )
    return JSONResponse(content=data, headers=response_headers)


@router.get("/v1/models")
async def openai_list_models(request: Request) -> dict:
    """
    GET /v1/models — OpenAI-compatible model list.
    Returns one entry per configured MODEL_ENDPOINT_N.

    All upstream /v1/models probes run concurrently via asyncio.gather
    so the response time is max(probe_ms) instead of sum(probe_ms).
    """
    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings

    async def _probe(m: LLMRouter) -> str:
        """Return the upstream model id, or a fallback string on error.

        Reuses the LLMRouter's shared AsyncClient (keep-alive connection pool)
        instead of creating a throw-away client per probe.
        """
        if m.model_name:
            return m.model_name
        try:
            client = m._get_client()
            if m.endpoint.rstrip("/").endswith("/api/v1"):
                model_url = f"{m.endpoint}/models"
            else:
                model_url = f"{m.endpoint}/v1/models"
            resp = await client.get(model_url, timeout=5.0)
            if resp.status_code == 200:
                ids = [e["id"] for e in resp.json().get("data", [])]
                if ids:
                    return ids[0]
        except Exception:
            pass
        return f"router-endpoint-{m.index}"

    # Probe all endpoints in parallel.
    model_ids: list[str] = await asyncio.gather(*(_probe(m) for m in pool))

    data_list = [
        {
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "router-llama",
            "meta": {
                "index": m.index,
                "endpoint": m.endpoint,
                "default": m.index == s.DEFAULT_MODEL,
            },
        }
        for m, model_id in zip(pool, model_ids)
    ]

    return {"object": "list", "data": data_list}


# ── Router-native schemas ─────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    """Friendlier input for direct/scripting use — message as a plain string."""

    message: str
    session_id: Optional[str] = None
    model_index: Optional[int] = None
    max_tokens: Optional[int] = 512
    temperature: float = 0.7
    stream: bool = False


class ChatResponse(BaseModel):
    """OpenAI envelope + router metadata."""

    id: str
    object: str = "chat.completion"
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, int]
    session_id: str
    memories_injected: int = 0
    x_cost_estimate: Optional[dict[str, Any]] = None


# ── Router-native endpoints ───────────────────────────────────────────────────


@router.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """Memory-enhanced chat with a plain-string message body."""
    memory: MemoryManager = request.app.state.memory
    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings

    session_id = _resolve_session(request, body.session_id)
    llm = _pick_model(pool, s.DEFAULT_MODEL, body.model_index)

    incoming = [{"role": "user", "content": body.message}]
    enriched, memories = await _build_messages(memory, session_id, incoming)

    try:
        data: dict = await llm.chat_completions(  # type: ignore[assignment]  # stream=False → always dict
            enriched,
            max_tokens=body.max_tokens or 512,
            temperature=body.temperature,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Upstream model error: {exc}"
        ) from exc

    assistant_text = _extract_content(data["choices"][0]["message"])
    asyncio.create_task(
        _persist(
            memory, session_id, body.message, assistant_text,
            memory_context="\n".join(memories) if memories else "",
            system_prompt=enriched[0].get("content", "") if enriched else "",
        )
    )
    asyncio.create_task(
        _eval_hook(
            request, session_id, body.message, assistant_text,
            memory_context="\n".join(memories) if memories else "",
            system_prompt=enriched[0].get("content", "") if enriched else "",
        )
    )

    return ChatResponse(
        id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:8]}"),
        object=data.get("object", "chat.completion"),
        model=data.get("model", f"endpoint-{llm.index}"),
        choices=data["choices"],
        usage=data.get(
            "usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        ),
        session_id=session_id,
        memories_injected=len(memories),
        x_cost_estimate=_estimate_cost(
            data.get("usage", {}),
            s.COST_INPUT_PER_M_TOKENS,
            s.COST_OUTPUT_PER_M_TOKENS,
            s.COST_CURRENCY,
        )
        if data.get("usage")
        else None,
    )


@router.get("/api/v1/sessions/{session_id}")
async def get_session(request: Request, session_id: str) -> dict:
    memory: MemoryManager = request.app.state.memory
    return {
        "session_id": session_id,
        "messages": await memory.get_short_term(session_id),
    }


@router.post("/api/v1/sessions/{session_id}/clear")
async def clear_session(request: Request, session_id: str) -> dict:
    memory: MemoryManager = request.app.state.memory
    await memory.clear_short_term(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/api/v1/models")
async def list_models(request: Request) -> dict:
    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings
    return {
        "models": [
            {
                "index": m.index,
                "endpoint": m.endpoint,
                "default": m.index == s.DEFAULT_MODEL,
            }
            for m in pool
        ]
    }
