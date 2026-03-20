"""
router-llama / utils/content_type.py

Utilities for inspecting the content parts of an OpenAI-style messages array
and classifying what modalities are present.

Design
──────
OpenAI-compatible messages carry content in two shapes:

  str   — plain text (legacy clients, simple curl calls)
  list  — multimodal content parts, e.g.:
            [{"type": "text",      "text": "what is this?"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}]

This module is intentionally side-effect-free (no I/O, no imports outside
stdlib/enum) so it can be tested in full isolation and imported from anywhere
in the codebase without circular-dependency risk.

Public API
──────────
  ContentType                — TEXT | IMAGE | MULTIMODAL
  detect_content_type(msgs)  — classify a messages list
  strip_image_parts(msgs)    — return a copy with image_url parts removed
"""

from __future__ import annotations

from enum import Enum
from typing import Any

# ── Enum ──────────────────────────────────────────────────────────────────────


class ContentType(str, Enum):
    """Modality classification of an OpenAI messages array."""

    TEXT = "text"
    """All content is plain text — safe to forward to any chat LLM."""

    IMAGE = "image"
    """One or more image_url parts are present, no text content alongside."""

    MULTIMODAL = "multimodal"
    """Both image_url parts and text parts are present in the same request."""


# ── Detection ─────────────────────────────────────────────────────────────────


def detect_content_type(messages: list[dict[str, Any]]) -> ContentType:
    """
    Inspect every message in *messages* and return the overall content type.

    Rules
    ─────
    - Any ``image_url`` part anywhere → at least IMAGE.
    - Any ``text`` part (or a top-level ``str`` content) alongside an image
      → MULTIMODAL.
    - No image parts at all → TEXT (default, cheapest path).

    Only user / assistant / system messages are inspected; role="tool" messages
    typically carry JSON strings and never image data, but they are not excluded
    — the function is deliberately generic.

    Args:
        messages: List of OpenAI-style message dicts, each with at least
                  ``{"role": str, "content": str | list | None}``.

    Returns:
        ContentType.TEXT        if no image parts are present.
        ContentType.IMAGE       if images are present but no text alongside.
        ContentType.MULTIMODAL  if both images and text are present.
    """
    has_image = False
    has_text = False

    for msg in messages:
        content = msg.get("content")

        if isinstance(content, str):
            if content.strip():
                has_text = True

        elif isinstance(content, list):
            for part in content:
                part_type = part.get("type", "")
                if part_type == "image_url":
                    has_image = True
                elif part_type == "text":
                    text_value = part.get("text", "")
                    if isinstance(text_value, str) and text_value.strip():
                        has_text = True
                else:
                    # Unknown / future part types (audio, file, …) are counted
                    # as text-like so they are not silently dropped.
                    has_text = True

        # content=None (tool-call assistant messages) — contributes nothing.

    if has_image and has_text:
        return ContentType.MULTIMODAL
    if has_image:
        return ContentType.IMAGE
    return ContentType.TEXT


# ── Stripping ─────────────────────────────────────────────────────────────────


def strip_image_parts(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Return a *copy* of *messages* with all ``image_url`` content parts removed.

    Behaviour per message
    ─────────────────────
    - ``content: str``   — unchanged (no image parts possible).
    - ``content: list``  — ``image_url`` parts are filtered out.
      * If the filtered list contains exactly one ``{"type": "text", …}`` part
        the content is simplified to a plain string (cleaner for text LLMs).
      * If the filtered list is empty after stripping (the message was
        image-only) the entire message is **omitted** from the output.
    - ``content: None``  — unchanged.

    This function never mutates the input dicts; all modifications are done
    on shallow copies so the original messages array stays intact.

    Args:
        messages: OpenAI-style message dicts.

    Returns:
        New list with image-free messages only.
    """
    result: list[dict[str, Any]] = []

    for msg in messages:
        content = msg.get("content")

        if not isinstance(content, list):
            # str / None — nothing to strip, keep as-is.
            result.append(msg)
            continue

        # Filter image_url parts, preserve everything else.
        text_parts = [p for p in content if p.get("type") != "image_url"]

        if not text_parts:
            # Message was image-only — drop it entirely so the text LLM does
            # not receive an empty content field.
            continue

        # Simplify single-text-part lists → plain string for cleaner payloads.
        if len(text_parts) == 1 and text_parts[0].get("type") == "text":
            simplified_content: str | list = text_parts[0].get("text", "")
        else:
            simplified_content = text_parts

        # Shallow copy the message dict and replace content.
        result.append({**msg, "content": simplified_content})

    return result


# ── Convenience predicates ────────────────────────────────────────────────────


def has_image(messages: list[dict[str, Any]]) -> bool:
    """Return True when any message contains at least one ``image_url`` part."""
    return detect_content_type(messages) in (ContentType.IMAGE, ContentType.MULTIMODAL)
