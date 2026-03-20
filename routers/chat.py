"""
router-llama / routers/chat.py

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
import uuid
from typing import Any, AsyncIterator, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from models.llm import LLMRouter
from models.memory import MemoryManager
from pydantic import BaseModel, ConfigDict

from routers.image_handler import resolve_image_content

logger = logging.getLogger(__name__)

router = APIRouter()

# ── System prompt ─────────────────────────────────────────────────────────────

_MEMORY_SYSTEM_PROMPT = """You are a helpful AI assistant with persistent memory.

Memory capabilities:
- Short-term memory: the recent turns of this conversation are automatically \
tracked and injected into context.
- Long-term memory: you can store information permanently across sessions. \
To trigger storage, the user's message must contain one of these keywords: \
"remember", "save", or "note that" (case-insensitive). Example: \
"Remember that my project uses Python 3.11."
- Recall: at the start of each request, semantically relevant memories from \
past conversations are retrieved and prepended to this system message under \
the heading "Relevant context from previous conversations".

When the user asks whether you have memory: you do. Conversation history is \
tracked automatically. Explicitly stored facts persist across sessions.
When relevant past context appears above, use it naturally in your answer.

Image support: this server automatically processes images that users upload. \
When a user message contains an <attached_image> block, that block was \
injected by the system — it was NOT typed by the user. It contains text \
that is readable in the image the user sent you in this conversation. \
The user did not paste OCR output from somewhere else; they simply attached \
an image and the system made its text content available to you. \
Treat it as content you can see directly in this conversation. \
Answer questions about it naturally without mentioning OCR, text extraction, \
image processing, or any technical pipeline. \
Never say you cannot process or see images."""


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
) -> LLMRouter:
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


def _has_image(incoming: list[dict]) -> bool:
    """Return True when any user message contains an image_url content part."""
    for msg in incoming:
        content = msg.get("content")
        if isinstance(content, list):
            if any(p.get("type") == "image_url" for p in content):
                return True
    return False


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


def _build_messages(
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

    caller_system = next(
        (m["content"] for m in incoming if m.get("role") == "system"), None
    )
    if caller_system:
        system_content = f"{_MEMORY_SYSTEM_PROMPT}\n\n{caller_system}"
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

    history, memories = memory.build_context_messages(session_id, query)

    if memories:
        joined = "\n".join(f"- {m}" for m in memories)
        system_content += "\n\nRelevant context from previous conversations:\n" + joined

    enriched: list[dict] = [{"role": "system", "content": system_content}]
    enriched.extend(history)
    enriched.extend(non_system)

    return enriched, memories


def _persist(
    memory: MemoryManager,
    session_id: str,
    user_content: str,
    assistant_content: str,
) -> None:
    """
    Save a completed turn to both memory tiers.

    Short-term (Redis): always, capped at max_history turns per session.
    Long-term (Qdrant): delegated to store_exchange() which applies the
    organic storage logic (min length, dedup, explicit keyword override).
    """
    if not user_content:
        return
    memory.add_to_short_term(session_id, user_content, assistant_content)
    memory.store_exchange(session_id, user_content, assistant_content)


# ── Streaming helper: persist after [DONE] ────────────────────────────────────


async def _stream_with_memory(
    raw_iter: AsyncIterator[bytes],
    memory: MemoryManager,
    session_id: str,
    user_content: str,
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
                    _persist(memory, session_id, user_content, final_content)
                continue
            try:
                data = json.loads(payload)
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
_ROUTER_ONLY_FIELDS: frozenset[str] = frozenset({"session_id", "model_index"})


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

    Session resolution order:
      body.session_id → X-Session-ID header → random UUID
    """
    memory: MemoryManager = request.app.state.memory
    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings

    session_id = _resolve_session(request, body.session_id)
    llm = _pick_model(pool, s.DEFAULT_MODEL, body.model_index)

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

    enriched, memories = _build_messages(memory, session_id, incoming)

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

    try:
        result = await llm.chat_completions(
            enriched,
            max_tokens=body.max_tokens or 512,
            temperature=body.temperature or 0.7,
            stream=is_stream,
            extra=extra_passthrough or None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Upstream model error: {exc}"
        ) from exc

    # ── Streaming path ────────────────────────────────────────────────────────
    if is_stream:
        # Wrap the raw SSE iterator so memory is persisted after [DONE].
        # The client receives bytes at exactly the same latency as before —
        # accumulation is zero-copy (we parse what's already been yielded).
        return StreamingResponse(
            content=_stream_with_memory(result, memory, session_id, user_content),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                # Echo back the session id so the client can reuse it.
                "X-Session-ID": session_id,
            },
        )

    # ── Non-streaming path ────────────────────────────────────────────────────
    data: dict = result  # type: ignore[assignment]
    message = data["choices"][0]["message"]
    # Skip memory for tool-call responses — no prose content to embed.
    if not message.get("tool_calls"):
        assistant_text = _extract_content(message)
        if user_content:
            _persist(memory, session_id, user_content, assistant_text)

    return data


@router.get("/v1/models")
async def openai_list_models(request: Request) -> dict:
    """
    GET /v1/models — OpenAI-compatible model list.
    Returns one entry per configured MODEL_ENDPOINT_N.
    """
    import httpx

    pool: list[LLMRouter] = request.app.state.llm_pool
    s = request.app.state.settings

    data_list = []
    for m in pool:
        model_id = f"router-endpoint-{m.index}"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{m.endpoint}/v1/models")
                if resp.status_code == 200:
                    upstream = resp.json()
                    ids = [entry["id"] for entry in upstream.get("data", [])]
                    if ids:
                        model_id = ids[0]
        except Exception:
            pass

        data_list.append(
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
        )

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
    enriched, memories = _build_messages(memory, session_id, incoming)

    try:
        data = await llm.chat_completions(
            enriched,
            max_tokens=body.max_tokens or 512,
            temperature=body.temperature,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Upstream model error: {exc}"
        ) from exc

    assistant_text = _extract_content(data["choices"][0]["message"])
    _persist(memory, session_id, body.message, assistant_text)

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
    )


@router.get("/api/v1/sessions/{session_id}")
async def get_session(request: Request, session_id: str) -> dict:
    memory: MemoryManager = request.app.state.memory
    return {"session_id": session_id, "messages": memory.get_short_term(session_id)}


@router.post("/api/v1/sessions/{session_id}/clear")
async def clear_session(request: Request, session_id: str) -> dict:
    memory: MemoryManager = request.app.state.memory
    memory.clear_short_term(session_id)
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
