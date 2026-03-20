"""
router-llama / routers/image_handler.py

OCR-based image routing — Phase 1.5.

Responsibility
──────────────
This module sits between the raw incoming messages and the LLM call.
When a request contains image_url content parts it decides what to do:

  1. Vision model online (Phase 3 future)
     → return messages unchanged; the vision LLM handles the image natively.

  2. No vision model, OCR enabled, readable text found
     → strip image parts, inject extracted text into the last user message,
        return the modified messages list.  The text LLM then answers based
        on the OCR content, transparently.

  3. No vision model, OCR enabled, no text found in the image
     → return a graceful inline response explaining the image contained no
        readable text (photo / diagram / logo without text content).

  4. No vision model, OCR disabled (paddleocr not installed)
     → return a graceful inline response explaining no vision capability is
        available and asking the user to describe the image.

  5. No image detected at all
     → return messages unchanged immediately (fast path, no work done).

Public API
──────────
  inject_ocr_context(messages, ocr_text)  → list[dict]
      Strip image parts from messages and append OCR text to the last
      user message as an annotated context block.

  resolve_image_content(request, incoming, session_id, is_stream)
      → list[dict] | Response
      Main entry point.  Returns either a (possibly modified) messages list
      that should be forwarded to the LLM, or a FastAPI Response that should
      be returned to the client immediately (short-circuit).

  NO_VISION_MESSAGE   — human-readable copy for the "no vision model" case
  NO_TEXT_MESSAGE     — human-readable copy for the "no text in image" case

Integration with chat.py
────────────────────────
    from routers.image_handler import resolve_image_content
    from fastapi import Response

    # after: incoming = [m.model_dump() for m in body.messages]
    resolved = await resolve_image_content(request, incoming, session_id, is_stream)
    if isinstance(resolved, Response):
        return resolved          # early exit
    incoming = resolved          # carry on with the enriched message list
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import Request, Response
from fastapi.responses import StreamingResponse
from models.capability import CapabilityRegistry, ModelCapability
from utils.content_type import has_image, strip_image_parts

logger = logging.getLogger(__name__)


# ── Graceful-reject copy ──────────────────────────────────────────────────────

NO_VISION_MESSAGE: str = (
    "I can see you've shared an image, but no vision model or OCR processor "
    "is currently available on this server. "
    "Please describe what you see in the image, paste any relevant text "
    "directly, or share the file path if you need help with its contents."
)

NO_TEXT_MESSAGE: str = (
    "I received your image but could not extract any readable text from it. "
    "This is likely a photograph, diagram, or illustration without printed "
    "text. Could you describe what the image shows, or tell me specifically "
    "what you need help with?"
)

# Header + footer that wrap the OCR block inside the user message.
# The framing sentence is critical: without it the model thinks the user is
# pasting OCR output from somewhere else rather than having uploaded an image
# in this conversation.  The sentence makes the origin unambiguous.
_OCR_BLOCK_OPEN: str = "\n\n[You received an image in this message. Here is what it contains:]\n<attached_image>\n"
_OCR_BLOCK_CLOSE: str = "\n</attached_image>"


# ── Inline response builders ──────────────────────────────────────────────────


def _make_inline_json(message_text: str, session_id: str) -> dict[str, Any]:
    """
    Build a minimal OpenAI-compatible chat.completion JSON response.

    Used for the non-streaming path when we short-circuit without calling
    the upstream LLM (no vision model, no OCR text, …).
    """
    return {
        "id": f"chatcmpl-router-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "router-llama",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": message_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _inline_sse_stream(
    message_text: str, session_id: str
) -> AsyncIterator[bytes]:
    """
    Emit a proper SSE stream containing *message_text* as the assistant reply.

    The stream follows the llama-server / OpenAI format exactly:
      data: {"choices":[{"delta":{"role":"assistant","content":""},...}]}
      data: {"choices":[{"delta":{"content":"<full message>"},...}]}
      data: {"choices":[{"delta":{},"finish_reason":"stop",...}]}
      data: [DONE]

    The full message is sent in a single content chunk — no word-by-word
    simulation — to keep latency minimal and the code simple.
    """
    chunk_id = f"chatcmpl-router-{uuid.uuid4().hex[:10]}"
    ts = int(time.time())

    def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
        payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": "router-llama",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    # Role announcement chunk (mirrors llama-server behaviour).
    yield _chunk({"role": "assistant", "content": ""})

    # Full content in one chunk.
    yield _chunk({"content": message_text})

    # Stop chunk.
    yield _chunk({}, finish_reason="stop")

    # Terminal sentinel.
    yield b"data: [DONE]\n\n"


def _make_inline_response(
    message_text: str, session_id: str, is_stream: bool
) -> Response:
    """
    Build the appropriate FastAPI Response for a short-circuit reply.

    Returns a StreamingResponse (SSE) when *is_stream* is True, or a plain
    JSONResponse-equivalent dict wrapped in a Response when False.

    Note: FastAPI serialises plain dicts returned from route handlers
    automatically, but here we are returning a Response object so that
    ``isinstance(resolved, Response)`` works as the early-exit check in
    chat.py.  We use StreamingResponse for both paths to keep the type
    uniform.
    """
    if is_stream:
        return StreamingResponse(
            content=_inline_sse_stream(message_text, session_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Session-ID": session_id,
            },
        )

    # Non-streaming: serialise to JSON ourselves so we can set headers.
    body = json.dumps(_make_inline_json(message_text, session_id)).encode()
    return Response(
        content=body,
        media_type="application/json",
        headers={"X-Session-ID": session_id},
    )


# ── OCR context injection ─────────────────────────────────────────────────────


def inject_ocr_context(
    messages: list[dict[str, Any]],
    ocr_text: str,
) -> list[dict[str, Any]]:
    """
    Return a copy of *messages* with image parts removed and OCR text appended.

    Steps
    ─────
    1. Strip all ``image_url`` content parts (keeps text parts intact).
    2. Find the last message with ``role == "user"``.
    3. Append the OCR text as a clearly-labelled annotation block so the LLM
       understands it came from an image, not from the user's own words.
    4. If no user message exists (unusual but safe to handle) append a
       synthetic user message containing only the OCR block.

    The annotation format is:

        <original user text>

        [You received an image in this message. Here is what it contains:]
        <attached_image>
        <ocr_text>
        </attached_image>

    The framing sentence before the XML block is essential: without it the
    model interprets the block as OCR output the user pasted from some other
    tool, rather than an image the user uploaded in this conversation.
    The system prompt (chat.py _MEMORY_SYSTEM_PROMPT) reinforces this by
    explicitly stating the block is system-injected, not user-typed.

    Args:
        messages : Original messages list (not mutated).
        ocr_text : Plain text extracted by OcrProcessor.

    Returns:
        New list with images stripped and OCR context injected.
    """
    clean = strip_image_parts(messages)
    annotation = f"{_OCR_BLOCK_OPEN}{ocr_text}{_OCR_BLOCK_CLOSE}"

    # Locate the last user message.
    last_user_idx = -1
    for i, msg in enumerate(clean):
        if msg.get("role") == "user":
            last_user_idx = i

    if last_user_idx == -1:
        # Edge case: no user message after stripping (image-only with no text).
        synthetic = {"role": "user", "content": annotation.strip()}
        return clean + [synthetic]

    msg = clean[last_user_idx]
    content = msg.get("content")

    if isinstance(content, str):
        new_content: str | list = content + annotation
    elif isinstance(content, list):
        new_content = list(content) + [{"type": "text", "text": annotation}]
    else:
        new_content = annotation.strip()

    result = list(clean)
    result[last_user_idx] = {**msg, "content": new_content}
    return result


# ── Main entry point ──────────────────────────────────────────────────────────


async def resolve_image_content(
    request: Request,
    incoming: list[dict[str, Any]],
    session_id: str,
    is_stream: bool,
) -> list[dict[str, Any]] | Response:
    """
    Inspect *incoming* for image content and decide how to handle it.

    Decision tree
    ─────────────
    • No image detected          → return *incoming* unchanged (fast path).
    • Vision model online        → return *incoming* unchanged (Phase 3: LLM handles it).
    • No vision, OCR runs, text found  → inject OCR text, return cleaned messages.
    • No vision, OCR runs, no text     → return graceful Response (no-text case).
    • No vision, OCR unavailable       → return graceful Response (no-vision case).

    Args:
        request    : FastAPI Request — used to access app.state singletons.
        incoming   : Raw messages list from the request body.
        session_id : Resolved session id (for X-Session-ID response header).
        is_stream  : Whether the client requested SSE streaming.

    Returns:
        list[dict]  — modified (or unchanged) messages to forward to the LLM.
        Response    — short-circuit reply to return directly to the client.
    """
    # Fast path: no image parts at all.
    if not has_image(incoming):
        return incoming

    # Phase 3 (future): vision model online → pass through unchanged.
    registry: CapabilityRegistry = getattr(
        request.app.state, "capability_registry", None
    )
    if registry is not None and registry.has_capability(ModelCapability.VISION):
        logger.info(
            "image_handler [session=%s]: vision model available, forwarding unchanged.",
            session_id,
        )
        return incoming

    # No vision model — attempt OCR.
    # Local import avoids circular dep at module level.
    from utils.ocr import OcrProcessor

    ocr: OcrProcessor | None = getattr(request.app.state, "ocr", None)

    if ocr is None:
        logger.info(
            "image_handler [session=%s]: OCR processor unavailable, returning graceful reject.",
            session_id,
        )
        return _make_inline_response(NO_VISION_MESSAGE, session_id, is_stream)

    logger.info(
        "image_handler [session=%s]: no vision model, running OCR on %d message(s).",
        session_id,
        len(incoming),
    )

    ocr_result = await ocr.extract_from_messages(incoming)

    if not ocr_result.has_text:
        logger.info(
            "image_handler [session=%s]: OCR found no readable text in image(s), "
            "returning graceful reject.",
            session_id,
        )
        return _make_inline_response(NO_TEXT_MESSAGE, session_id, is_stream)

    logger.info(
        "image_handler [session=%s]: OCR extracted %d chars from %d image(s).",
        session_id,
        len(ocr_result.text),
        ocr_result.source_count,
    )

    return inject_ocr_context(incoming, ocr_result.text)
