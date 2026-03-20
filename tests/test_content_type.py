"""
tests/test_content_type.py

Unit tests for utils/content_type.py.

Coverage targets
────────────────
  detect_content_type  — TEXT / IMAGE / MULTIMODAL classification
  strip_image_parts    — image removal, simplification, mutation safety
  has_image            — convenience predicate
"""

from __future__ import annotations

import copy

import pytest
from utils.content_type import (
    ContentType,
    detect_content_type,
    has_image,
    strip_image_parts,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _text_msg(content: str, role: str = "user") -> dict:
    return {"role": role, "content": content}


def _list_msg(*parts, role: str = "user") -> dict:
    return {"role": role, "content": list(parts)}


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def _image_part(url: str = "data:image/png;base64,abc123") -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _audio_part() -> dict:
    return {"type": "input_audio", "input_audio": {"data": "base64..."}}


# ── detect_content_type ───────────────────────────────────────────────────────


class TestDetectContentType:
    """Tests for detect_content_type(messages)."""

    # ── TEXT cases ─────────────────────────────────────────────────────────

    def test_empty_list_returns_text(self):
        assert detect_content_type([]) == ContentType.TEXT

    def test_plain_string_content_returns_text(self):
        msgs = [_text_msg("hello")]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_whitespace_string_counts_as_text(self):
        # Non-empty stripped string → TEXT
        msgs = [_text_msg("   some text   ")]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_empty_string_content_returns_text(self):
        # Empty string contributes nothing, but still TEXT (no image)
        msgs = [_text_msg("")]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_list_with_only_text_parts_returns_text(self):
        msgs = [_list_msg(_text_part("what is 2+2?"))]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_multiple_text_messages_returns_text(self):
        msgs = [
            {"role": "system", "content": "You are helpful."},
            _text_msg("hello", role="user"),
            _text_msg("hi there", role="assistant"),
        ]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_none_content_returns_text(self):
        # tool-call assistant messages have content=None
        msgs = [{"role": "assistant", "content": None, "tool_calls": [...]}]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_missing_content_key_returns_text(self):
        msgs = [{"role": "user"}]  # no content key at all
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_empty_list_content_returns_text(self):
        msgs = [{"role": "user", "content": []}]
        assert detect_content_type(msgs) == ContentType.TEXT

    # ── IMAGE cases ────────────────────────────────────────────────────────

    def test_single_image_part_returns_image(self):
        msgs = [_list_msg(_image_part())]
        assert detect_content_type(msgs) == ContentType.IMAGE

    def test_image_only_message_no_text_elsewhere_returns_image(self):
        # System message with None content + user message with only image
        msgs = [
            {"role": "system", "content": None},
            _list_msg(_image_part()),
        ]
        assert detect_content_type(msgs) == ContentType.IMAGE

    def test_multiple_image_parts_returns_image(self):
        msgs = [_list_msg(_image_part(), _image_part("data:image/jpeg;base64,xyz"))]
        assert detect_content_type(msgs) == ContentType.IMAGE

    # ── MULTIMODAL cases ───────────────────────────────────────────────────

    def test_image_and_text_in_same_message_returns_multimodal(self):
        msgs = [_list_msg(_image_part(), _text_part("describe this"))]
        assert detect_content_type(msgs) == ContentType.MULTIMODAL

    def test_image_in_one_message_text_in_another_returns_multimodal(self):
        msgs = [
            _text_msg("here is an image:", role="user"),
            _list_msg(_image_part(), role="user"),
        ]
        assert detect_content_type(msgs) == ContentType.MULTIMODAL

    def test_image_with_string_text_in_other_message_returns_multimodal(self):
        msgs = [
            {"role": "system", "content": "You are helpful."},
            _list_msg(_image_part(), role="user"),
        ]
        assert detect_content_type(msgs) == ContentType.MULTIMODAL

    def test_image_alongside_unknown_part_type_returns_multimodal(self):
        # Unknown part types are treated as text-like, so IMAGE + unknown = MULTIMODAL
        msgs = [_list_msg(_image_part(), _audio_part())]
        assert detect_content_type(msgs) == ContentType.MULTIMODAL

    # ── ContentType enum values ────────────────────────────────────────────

    def test_content_type_values_are_strings(self):
        assert ContentType.TEXT == "text"
        assert ContentType.IMAGE == "image"
        assert ContentType.MULTIMODAL == "multimodal"

    def test_content_type_is_str_subclass(self):
        assert isinstance(ContentType.TEXT, str)
        assert isinstance(ContentType.IMAGE, str)
        assert isinstance(ContentType.MULTIMODAL, str)

    # ── Unknown / future part types ────────────────────────────────────────

    def test_unknown_part_type_alone_returns_text(self):
        msgs = [_list_msg(_audio_part())]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_text_part_with_empty_string_does_not_count_as_text(self):
        # text part with empty string value → has_text stays False
        msgs = [_list_msg({"type": "text", "text": ""})]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_text_part_with_whitespace_only_does_not_count_as_text(self):
        msgs = [_list_msg({"type": "text", "text": "   "})]
        assert detect_content_type(msgs) == ContentType.TEXT

    def test_text_part_with_non_string_text_value(self):
        # Defensive: text value is not a string
        msgs = [_list_msg({"type": "text", "text": 42})]
        # 42 is not a str so it doesn't satisfy isinstance(text_value, str)
        assert detect_content_type(msgs) == ContentType.TEXT


# ── strip_image_parts ─────────────────────────────────────────────────────────


class TestStripImageParts:
    """Tests for strip_image_parts(messages)."""

    # ── Non-list content is unchanged ─────────────────────────────────────

    def test_string_content_unchanged(self):
        msgs = [_text_msg("hello")]
        result = strip_image_parts(msgs)
        assert result == msgs

    def test_none_content_unchanged(self):
        msgs = [{"role": "assistant", "content": None}]
        result = strip_image_parts(msgs)
        assert result == msgs

    def test_empty_list_input(self):
        assert strip_image_parts([]) == []

    # ── Image-only messages are dropped ───────────────────────────────────

    def test_image_only_message_is_dropped(self):
        msgs = [_list_msg(_image_part())]
        result = strip_image_parts(msgs)
        assert result == []

    def test_multiple_image_only_messages_all_dropped(self):
        msgs = [
            _list_msg(_image_part()),
            _list_msg(_image_part("data:image/jpeg;base64,abc")),
        ]
        result = strip_image_parts(msgs)
        assert result == []

    # ── Single text part is simplified to plain string ────────────────────

    def test_single_text_part_simplified_to_string(self):
        msgs = [_list_msg(_text_part("hello"))]
        result = strip_image_parts(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "hello"

    def test_image_stripped_leaving_single_text_part_simplified(self):
        msgs = [_list_msg(_image_part(), _text_part("describe this"))]
        result = strip_image_parts(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "describe this"

    # ── Multiple text parts remain as a list ──────────────────────────────

    def test_image_stripped_leaving_multiple_parts_stays_list(self):
        msgs = [_list_msg(_text_part("part1"), _image_part(), _text_part("part2"))]
        result = strip_image_parts(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        assert content[0]["text"] == "part1"
        assert content[1]["text"] == "part2"

    def test_two_text_parts_no_image_stays_as_list(self):
        msgs = [_list_msg(_text_part("a"), _text_part("b"))]
        result = strip_image_parts(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2

    # ── Mixed messages: only image-containing ones are modified ───────────

    def test_preserves_text_only_messages_intact(self):
        msgs = [
            _text_msg("system prompt", role="system"),
            _list_msg(_image_part(), _text_part("what is this?")),
        ]
        result = strip_image_parts(msgs)
        assert len(result) == 2
        assert result[0]["content"] == "system prompt"
        assert result[1]["content"] == "what is this?"

    def test_preserves_message_role_and_extra_fields(self):
        msgs = [
            {
                "role": "user",
                "content": [_text_part("hi"), _image_part()],
                "name": "alice",
            }
        ]
        result = strip_image_parts(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["name"] == "alice"
        assert result[0]["content"] == "hi"

    # ── Mutation safety ────────────────────────────────────────────────────

    def test_original_messages_not_mutated(self):
        original_part = _image_part()
        original_msg = _list_msg(original_part, _text_part("hello"))
        msgs = [original_msg]
        original_deep = copy.deepcopy(msgs)

        strip_image_parts(msgs)

        assert msgs == original_deep

    def test_returns_new_list_not_same_reference(self):
        msgs = [_text_msg("hello")]
        result = strip_image_parts(msgs)
        assert result is not msgs

    def test_unmodified_messages_are_same_dict_reference(self):
        # Messages whose content is NOT a list are not copied — same dict ref.
        msg = _text_msg("hello")
        result = strip_image_parts([msg])
        assert result[0] is msg

    # ── Edge cases ─────────────────────────────────────────────────────────

    def test_empty_list_content_gives_no_text_parts_drops_message(self):
        msgs = [{"role": "user", "content": []}]
        result = strip_image_parts(msgs)
        # Empty list → no text_parts → message is dropped
        assert result == []

    def test_non_image_non_text_parts_are_preserved(self):
        msgs = [_list_msg(_audio_part(), _image_part())]
        result = strip_image_parts(msgs)
        assert len(result) == 1
        # audio part preserved; image removed; single part → simplified
        content = result[0]["content"]
        # The audio part is not {"type": "text"} so it stays as a list element
        # (single non-text part → stays as list since type != "text")
        assert isinstance(content, list)
        assert content[0]["type"] == "input_audio"


# ── has_image ─────────────────────────────────────────────────────────────────


class TestHasImage:
    """Tests for the has_image() convenience predicate."""

    def test_returns_false_for_text_only(self):
        msgs = [_text_msg("hello")]
        assert has_image(msgs) is False

    def test_returns_true_for_image_only(self):
        msgs = [_list_msg(_image_part())]
        assert has_image(msgs) is True

    def test_returns_true_for_multimodal(self):
        msgs = [_list_msg(_image_part(), _text_part("describe"))]
        assert has_image(msgs) is True

    def test_returns_false_for_empty_list(self):
        assert has_image([]) is False

    def test_returns_false_for_none_content_messages(self):
        msgs = [{"role": "assistant", "content": None}]
        assert has_image(msgs) is False

    def test_returns_false_for_list_content_with_only_text_parts(self):
        msgs = [_list_msg(_text_part("no images here"))]
        assert has_image(msgs) is False

    def test_returns_true_when_image_in_second_message(self):
        msgs = [
            _text_msg("context", role="system"),
            _list_msg(_image_part(), role="user"),
        ]
        assert has_image(msgs) is True

    def test_returns_bool_type(self):
        assert type(has_image([])) is bool
        assert type(has_image([_list_msg(_image_part())])) is bool
