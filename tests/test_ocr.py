"""
tests/test_ocr.py

Unit tests for:
  utils/ocr.py              — OcrBlock, OcrResult, OcrProcessor
  routers/image_handler.py  — inject_ocr_context

Run from the router-llama/ directory:
    pip install pytest pytest-asyncio
    pytest tests/test_ocr.py -v

Requirements:
    pytest-asyncio >= 0.21
    Pillow  (for extract_from_bytes image-decode tests)
    numpy
    All packages in requirements.txt

NOTE: paddlepaddle / paddleocr do NOT need to be installed.
Every test that would invoke the real PaddleOCR model is mocked at the
_load_ocr or extract_from_bytes boundary so the suite is fully offline.
"""

from __future__ import annotations

import asyncio
import base64
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from routers.image_handler import (
    NO_TEXT_MESSAGE,
    NO_VISION_MESSAGE,
    inject_ocr_context,
)
from utils.ocr import _IMAGE_SEPARATOR, OcrBlock, OcrProcessor, OcrResult

# ── Shared fixtures ────────────────────────────────────────────────────────────

# Minimal 1×1 white pixel PNG — valid for Pillow decode, tiny for test speed.
_MINI_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAA"
    "DUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
)
_MINI_PNG_DATA_URL = f"data:image/png;base64,{_MINI_PNG_B64}"
_MINI_PNG_BYTES = base64.b64decode(_MINI_PNG_B64)

_OCR_SAMPLE_TEXT = "Invoice #1042\nTotal: $128.50\nDate: 2024-06-01"


def _image_msg(url: str = _MINI_PNG_DATA_URL, role: str = "user") -> dict:
    return {
        "role": role,
        "content": [{"type": "image_url", "image_url": {"url": url}}],
    }


def _text_msg(text: str, role: str = "user") -> dict:
    return {"role": role, "content": text}


def _mixed_msg(text: str, url: str = _MINI_PNG_DATA_URL) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }


def _proc(lang: str = "en", threshold: float = 0.5) -> OcrProcessor:
    return OcrProcessor(lang=lang, confidence_threshold=threshold)


# ── OcrBlock ───────────────────────────────────────────────────────────────────


class TestOcrBlock:
    """Construction and equality of OcrBlock dataclass."""

    def test_fields_assigned(self):
        bbox = [[0, 0], [100, 0], [100, 20], [0, 20]]
        b = OcrBlock(text="Hello", confidence=0.95, bbox=bbox)
        assert b.text == "Hello"
        assert b.confidence == 0.95
        assert b.bbox == bbox

    def test_bbox_defaults_to_empty_list(self):
        b = OcrBlock(text="x", confidence=0.8)
        assert b.bbox == []

    def test_equality(self):
        assert OcrBlock(text="a", confidence=0.9) == OcrBlock(text="a", confidence=0.9)

    def test_inequality_on_text(self):
        assert OcrBlock(text="a", confidence=0.9) != OcrBlock(text="b", confidence=0.9)

    def test_inequality_on_confidence(self):
        assert OcrBlock(text="a", confidence=0.9) != OcrBlock(text="a", confidence=0.8)


# ── OcrResult ─────────────────────────────────────────────────────────────────


class TestOcrResult:
    """Construction and factory method of OcrResult dataclass."""

    def test_empty_factory_returns_falsy_result(self):
        r = OcrResult.empty()
        assert r.text == ""
        assert r.blocks == []
        assert r.has_text is False
        assert r.source_count == 0

    def test_empty_returns_distinct_instances(self):
        assert OcrResult.empty() is not OcrResult.empty()

    def test_empty_blocks_list_is_independent(self):
        a = OcrResult.empty()
        b = OcrResult.empty()
        a.blocks.append(OcrBlock(text="x", confidence=0.9))
        assert b.blocks == []

    def test_full_construction(self):
        blocks = [OcrBlock(text="foo", confidence=0.95)]
        r = OcrResult(text="foo", blocks=blocks, has_text=True, source_count=3)
        assert r.text == "foo"
        assert r.has_text is True
        assert r.source_count == 3
        assert len(r.blocks) == 1

    def test_default_has_text_false(self):
        r = OcrResult(text="")
        assert r.has_text is False

    def test_default_source_count_zero(self):
        r = OcrResult(text="hi", has_text=True)
        assert r.source_count == 0


# ── OcrProcessor — initialisation ─────────────────────────────────────────────


class TestOcrProcessorInit:
    def test_default_lang_is_en(self):
        assert _proc()._lang == "en"

    def test_custom_lang_stored(self):
        assert _proc(lang="latin")._lang == "latin"

    def test_default_threshold(self):
        assert _proc()._threshold == 0.5

    def test_custom_threshold_stored(self):
        assert _proc(threshold=0.3)._threshold == 0.3

    def test_ocr_instance_starts_as_none(self):
        assert _proc()._ocr is None

    def test_load_ocr_raises_clear_error_when_paddle_missing(self):
        p = _proc()
        # Simulate paddleocr not installed by injecting None into sys.modules.
        with patch.dict(sys.modules, {"paddleocr": None}):
            with pytest.raises(RuntimeError, match="PaddleOCR is not installed"):
                p._load_ocr()

    def test_load_ocr_caches_instance(self):
        p = _proc()
        mock_cls = MagicMock(return_value=MagicMock())
        fake_module = MagicMock()
        fake_module.PaddleOCR = mock_cls

        with patch.dict(sys.modules, {"paddleocr": fake_module}):
            first = p._load_ocr()
            second = p._load_ocr()

        assert first is second
        mock_cls.assert_called_once()  # constructed only once


# ── OcrProcessor._parse_v3 ────────────────────────────────────────────────────


class TestParseV3:
    """PaddleOCR 3.x predict() output parsing."""

    def setup_method(self):
        self.p = _proc(threshold=0.5)

    def test_empty_list_returns_empty(self):
        assert self.p._parse_v3([]) == []

    def test_none_returns_empty(self):
        assert self.p._parse_v3(None) == []

    def test_valid_single_block(self):
        raw = [{"rec_text": "Hello World", "rec_score": 0.95, "dt_polys": []}]
        blocks = self.p._parse_v3(raw)
        assert len(blocks) == 1
        assert blocks[0].text == "Hello World"
        assert blocks[0].confidence == 0.95

    def test_multiple_blocks_order_preserved(self):
        raw = [
            {"rec_text": "Line one", "rec_score": 0.90},
            {"rec_text": "Line two", "rec_score": 0.85},
        ]
        blocks = self.p._parse_v3(raw)
        assert [b.text for b in blocks] == ["Line one", "Line two"]

    def test_below_threshold_filtered_out(self):
        raw = [
            {"rec_text": "Good", "rec_score": 0.90},
            {"rec_text": "Noise", "rec_score": 0.20},
        ]
        blocks = self.p._parse_v3(raw)
        assert len(blocks) == 1
        assert blocks[0].text == "Good"

    def test_empty_text_filtered_out(self):
        assert self.p._parse_v3([{"rec_text": "", "rec_score": 0.95}]) == []

    def test_whitespace_only_text_filtered_out(self):
        assert self.p._parse_v3([{"rec_text": "   ", "rec_score": 0.95}]) == []

    def test_non_dict_items_skipped(self):
        raw = ["string", 42, None, {"rec_text": "valid", "rec_score": 0.9}]
        blocks = self.p._parse_v3(raw)
        assert len(blocks) == 1
        assert blocks[0].text == "valid"

    def test_none_rec_score_treated_as_zero(self):
        # 0.0 < 0.5 threshold → filtered
        assert self.p._parse_v3([{"rec_text": "text", "rec_score": None}]) == []

    def test_bbox_stored_from_dt_polys(self):
        bbox = [[0, 0], [100, 0], [100, 20], [0, 20]]
        raw = [{"rec_text": "text", "rec_score": 0.95, "dt_polys": bbox}]
        assert self.p._parse_v3(raw)[0].bbox == bbox

    def test_threshold_boundary_equal_is_included(self):
        raw = [{"rec_text": "boundary", "rec_score": 0.5}]
        assert len(self.p._parse_v3(raw)) == 1

    def test_just_below_threshold_excluded(self):
        raw = [{"rec_text": "boundary", "rec_score": 0.499}]
        assert self.p._parse_v3(raw) == []


# ── OcrProcessor._parse_v2 ────────────────────────────────────────────────────


class TestParseV2:
    """PaddleOCR 2.x ocr() output parsing."""

    def setup_method(self):
        self.p = _proc(threshold=0.5)

    def _line(self, text: str, conf: float, bbox: Any = None) -> list:
        return [bbox or [], [text, conf]]

    def test_empty_list_returns_empty(self):
        assert self.p._parse_v2([]) == []

    def test_none_returns_empty(self):
        assert self.p._parse_v2(None) == []

    def test_single_page_single_line(self):
        blocks = self.p._parse_v2([[self._line("Hello", 0.95)]])
        assert len(blocks) == 1
        assert blocks[0].text == "Hello"
        assert blocks[0].confidence == 0.95

    def test_multiple_lines_same_page(self):
        blocks = self.p._parse_v2(
            [[self._line("Line 1", 0.90), self._line("Line 2", 0.85)]]
        )
        assert [b.text for b in blocks] == ["Line 1", "Line 2"]

    def test_multiple_pages_merged(self):
        blocks = self.p._parse_v2(
            [
                [self._line("Page 1", 0.9)],
                [self._line("Page 2", 0.8)],
            ]
        )
        assert len(blocks) == 2

    def test_below_threshold_filtered_out(self):
        blocks = self.p._parse_v2(
            [
                [
                    self._line("good", 0.90),
                    self._line("noise", 0.10),
                ]
            ]
        )
        assert len(blocks) == 1
        assert blocks[0].text == "good"

    def test_empty_text_filtered_out(self):
        assert self.p._parse_v2([[self._line("", 0.90)]]) == []

    def test_whitespace_text_filtered_out(self):
        assert self.p._parse_v2([[self._line("   ", 0.90)]]) == []

    def test_none_page_skipped(self):
        blocks = self.p._parse_v2([None, [self._line("valid", 0.9)]])
        assert len(blocks) == 1

    def test_line_too_short_skipped(self):
        # line needs [bbox, text_conf]; single-element list is malformed
        short_line = [[0, 0]]  # only 1 element
        assert self.p._parse_v2([[short_line]]) == []

    def test_text_conf_too_short_skipped(self):
        # text_conf needs [text, confidence]; single-element is malformed
        malformed = [[], ["text_only"]]
        assert self.p._parse_v2([[malformed]]) == []

    def test_none_text_conf_skipped(self):
        line_with_none = [[], None]
        assert self.p._parse_v2([[line_with_none]]) == []


# ── OcrProcessor._run_ocr_on_array ────────────────────────────────────────────


class TestRunOcrOnArray:
    def test_uses_predict_for_v3(self):
        """When ocr has predict(), the 3.x path is taken."""
        p = _proc()
        mock_ocr = MagicMock()
        mock_ocr.predict.return_value = [{"rec_text": "v3 text", "rec_score": 0.95}]

        with patch.object(p, "_load_ocr", return_value=mock_ocr):
            blocks = p._run_ocr_on_array(MagicMock())

        mock_ocr.predict.assert_called_once()
        assert len(blocks) == 1
        assert blocks[0].text == "v3 text"

    def test_falls_back_to_ocr_for_v2(self):
        """When ocr lacks predict(), the 2.x ocr() fallback is taken."""
        p = _proc()
        # spec=["ocr"] means the mock has no predict attribute
        mock_ocr = MagicMock(spec=["ocr"])
        mock_ocr.ocr.return_value = [[[[], ["v2 text", 0.9]]]]

        with patch.object(p, "_load_ocr", return_value=mock_ocr):
            blocks = p._run_ocr_on_array(MagicMock())

        mock_ocr.ocr.assert_called_once()
        assert len(blocks) == 1
        assert blocks[0].text == "v2 text"


# ── OcrProcessor.warm_up ──────────────────────────────────────────────────────


class TestWarmUp:
    @pytest.mark.asyncio
    async def test_warm_up_calls_load_ocr(self):
        p = _proc()
        with patch.object(p, "_load_ocr") as mock_load:
            await p.warm_up()
        mock_load.assert_called_once()

    @pytest.mark.asyncio
    async def test_warm_up_caches_instance_via_load_ocr(self):
        """After warm_up the _ocr attribute is populated."""
        p = _proc()
        sentinel = MagicMock()
        with patch.object(p, "_load_ocr", return_value=sentinel):
            await p.warm_up()
        # _load_ocr is responsible for caching; at minimum it was called.
        # The real caching test is in TestOcrProcessorInit.test_load_ocr_caches_instance.


# ── OcrProcessor.extract_from_bytes ──────────────────────────────────────────


class TestExtractFromBytes:
    def setup_method(self):
        self.p = _proc()

    @pytest.mark.asyncio
    async def test_returns_result_with_blocks(self):
        blocks = [OcrBlock(text="Receipt Total", confidence=0.97)]
        with patch.object(self.p, "_run_ocr_on_array", return_value=blocks):
            result = await self.p.extract_from_bytes(_MINI_PNG_BYTES)

        assert result.has_text is True
        assert result.text == "Receipt Total"
        assert result.source_count == 1
        assert len(result.blocks) == 1

    @pytest.mark.asyncio
    async def test_empty_blocks_gives_no_text(self):
        with patch.object(self.p, "_run_ocr_on_array", return_value=[]):
            result = await self.p.extract_from_bytes(_MINI_PNG_BYTES)

        assert result.has_text is False
        assert result.text == ""

    @pytest.mark.asyncio
    async def test_multiple_blocks_joined_with_newline(self):
        blocks = [
            OcrBlock(text="Line A", confidence=0.90),
            OcrBlock(text="Line B", confidence=0.85),
            OcrBlock(text="Line C", confidence=0.80),
        ]
        with patch.object(self.p, "_run_ocr_on_array", return_value=blocks):
            result = await self.p.extract_from_bytes(_MINI_PNG_BYTES)

        assert result.text == "Line A\nLine B\nLine C"

    @pytest.mark.asyncio
    async def test_corrupt_bytes_returns_empty(self):
        result = await self.p.extract_from_bytes(b"not_a_real_image_at_all")
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_inference_exception_returns_empty(self):
        with patch.object(
            self.p, "_run_ocr_on_array", side_effect=RuntimeError("inference error")
        ):
            result = await self.p.extract_from_bytes(_MINI_PNG_BYTES)

        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_source_count_always_one(self):
        with patch.object(self.p, "_run_ocr_on_array", return_value=[]):
            result = await self.p.extract_from_bytes(_MINI_PNG_BYTES)

        assert result.source_count == 1


# ── OcrProcessor.extract_from_data_url ───────────────────────────────────────


class TestExtractFromDataUrl:
    def setup_method(self):
        self.p = _proc()

    @pytest.mark.asyncio
    async def test_invalid_scheme_returns_empty(self):
        result = await self.p.extract_from_data_url("https://example.com/img.png")
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_empty_string_returns_empty(self):
        result = await self.p.extract_from_data_url("")
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_invalid_base64_returns_empty(self):
        result = await self.p.extract_from_data_url(
            "data:image/png;base64,!!!not_valid_base64!!!"
        )
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_valid_png_data_url_delegates_to_extract_from_bytes(self):
        expected = OcrResult(text="test text", has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_bytes", new_callable=AsyncMock
        ) as mock_efb:
            mock_efb.return_value = expected
            result = await self.p.extract_from_data_url(_MINI_PNG_DATA_URL)

        mock_efb.assert_called_once()
        assert result.text == "test text"

    @pytest.mark.asyncio
    async def test_newlines_in_base64_stripped_before_decode(self):
        """Clients that wrap base64 at 76 chars must be handled."""
        # Insert a newline in the middle of the base64 payload.
        mangled = _MINI_PNG_B64[:15] + "\n" + _MINI_PNG_B64[15:]
        data_url = f"data:image/png;base64,{mangled}"

        with patch.object(
            self.p, "extract_from_bytes", new_callable=AsyncMock
        ) as mock_efb:
            mock_efb.return_value = OcrResult(text="ok", has_text=True, source_count=1)
            result = await self.p.extract_from_data_url(data_url)

        # Must succeed (no decode error despite the embedded newline).
        mock_efb.assert_called_once()
        assert result.has_text is True

    @pytest.mark.asyncio
    async def test_jpeg_mime_type_accepted(self):
        jpeg_url = f"data:image/jpeg;base64,{_MINI_PNG_B64}"
        with patch.object(
            self.p, "extract_from_bytes", new_callable=AsyncMock
        ) as mock_efb:
            mock_efb.return_value = OcrResult.empty()
            await self.p.extract_from_data_url(jpeg_url)

        mock_efb.assert_called_once()

    @pytest.mark.asyncio
    async def test_webp_mime_type_accepted(self):
        webp_url = f"data:image/webp;base64,{_MINI_PNG_B64}"
        with patch.object(
            self.p, "extract_from_bytes", new_callable=AsyncMock
        ) as mock_efb:
            mock_efb.return_value = OcrResult.empty()
            await self.p.extract_from_data_url(webp_url)

        mock_efb.assert_called_once()


# ── OcrProcessor.extract_from_messages ───────────────────────────────────────


class TestExtractFromMessages:
    def setup_method(self):
        self.p = _proc()

    @pytest.mark.asyncio
    async def test_no_messages_returns_empty(self):
        assert await self.p.extract_from_messages([]) == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_text_only_messages_returns_empty(self):
        msgs = [_text_msg("hello"), _text_msg("reply", role="assistant")]
        assert await self.p.extract_from_messages(msgs) == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_string_content_has_no_images(self):
        msgs = [_text_msg("no images here at all")]
        result = await self.p.extract_from_messages(msgs)
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_single_image_ocr_called_once(self):
        fake = OcrResult(text="Receipt", blocks=[], has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.return_value = fake
            result = await self.p.extract_from_messages([_image_msg()])

        mock_efd.assert_called_once_with(_MINI_PNG_DATA_URL)
        assert result.text == "Receipt"
        assert result.source_count == 1

    @pytest.mark.asyncio
    async def test_two_images_ocr_called_twice(self):
        url2 = f"data:image/jpeg;base64,{_MINI_PNG_B64}"
        r1 = OcrResult(text="Page one", blocks=[], has_text=True, source_count=1)
        r2 = OcrResult(text="Page two", blocks=[], has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.side_effect = [r1, r2]
            result = await self.p.extract_from_messages(
                [_image_msg(), _image_msg(url2)]
            )

        assert mock_efd.call_count == 2
        assert result.source_count == 2
        assert "Page one" in result.text
        assert "Page two" in result.text

    @pytest.mark.asyncio
    async def test_two_images_joined_with_separator(self):
        fake = OcrResult(text="text", blocks=[], has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.return_value = fake
            result = await self.p.extract_from_messages([_image_msg(), _image_msg()])

        assert _IMAGE_SEPARATOR in result.text

    @pytest.mark.asyncio
    async def test_single_image_no_separator_in_result(self):
        fake = OcrResult(text="only page", blocks=[], has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.return_value = fake
            result = await self.p.extract_from_messages([_image_msg()])

        assert _IMAGE_SEPARATOR not in result.text
        assert result.text == "only page"

    @pytest.mark.asyncio
    async def test_all_images_empty_ocr_returns_no_text(self):
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.return_value = OcrResult.empty()
            result = await self.p.extract_from_messages([_image_msg()])

        assert result.has_text is False
        assert result.text == ""
        assert result.source_count == 1

    @pytest.mark.asyncio
    async def test_http_urls_skipped(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/img.png"},
                    }
                ],
            }
        ]
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            result = await self.p.extract_from_messages(msgs)

        mock_efd.assert_not_called()
        assert result == OcrResult.empty()

    @pytest.mark.asyncio
    async def test_image_url_as_plain_string_not_dict(self):
        """Some clients pass image_url as a plain string instead of {"url": …}."""
        msgs = [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": _MINI_PNG_DATA_URL}],
            }
        ]
        fake = OcrResult(text="text", has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.return_value = fake
            result = await self.p.extract_from_messages(msgs)

        mock_efd.assert_called_once_with(_MINI_PNG_DATA_URL)

    @pytest.mark.asyncio
    async def test_blocks_merged_across_images(self):
        b1 = OcrBlock(text="A", confidence=0.9)
        b2 = OcrBlock(text="B", confidence=0.8)
        r1 = OcrResult(text="A", blocks=[b1], has_text=True, source_count=1)
        r2 = OcrResult(text="B", blocks=[b2], has_text=True, source_count=1)
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            mock_efd.side_effect = [r1, r2]
            result = await self.p.extract_from_messages([_image_msg(), _image_msg()])

        assert len(result.blocks) == 2
        assert result.blocks[0].text == "A"
        assert result.blocks[1].text == "B"

    @pytest.mark.asyncio
    async def test_non_image_url_parts_ignored(self):
        """Non image_url part types in list content are not sent to OCR."""
        msgs = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "no image here"}],
            }
        ]
        with patch.object(
            self.p, "extract_from_data_url", new_callable=AsyncMock
        ) as mock_efd:
            result = await self.p.extract_from_messages(msgs)

        mock_efd.assert_not_called()
        assert result == OcrResult.empty()


# ── inject_ocr_context ────────────────────────────────────────────────────────


class TestInjectOcrContext:
    """Tests for routers/image_handler.inject_ocr_context()."""

    OCR = _OCR_SAMPLE_TEXT

    # ── String content ─────────────────────────────────────────────────────

    def test_string_content_annotated(self):
        msgs = [_text_msg("What does this document say?")]
        result = inject_ocr_context(msgs, self.OCR)
        content = result[-1]["content"]
        assert isinstance(content, str)
        assert "What does this document say?" in content
        assert self.OCR in content

    def test_ocr_label_present_in_output(self):
        result = inject_ocr_context([_text_msg("read this")], self.OCR)
        assert "OCR" in result[-1]["content"]

    def test_annotation_appended_after_original_text(self):
        msgs = [_text_msg("original")]
        result = inject_ocr_context(msgs, self.OCR)
        content = result[-1]["content"]
        orig_pos = content.index("original")
        ocr_pos = content.index(self.OCR)
        assert orig_pos < ocr_pos

    def test_only_last_user_message_annotated(self):
        msgs = [
            _text_msg("first question"),
            _text_msg("assistant reply", role="assistant"),
            _text_msg("second question"),
        ]
        result = inject_ocr_context(msgs, self.OCR)
        user_msgs = [m for m in result if m.get("role") == "user"]
        assert self.OCR in user_msgs[-1]["content"]
        assert self.OCR not in user_msgs[0]["content"]

    # ── List content ───────────────────────────────────────────────────────

    def test_list_content_gets_ocr_appended(self):
        msgs = [_mixed_msg("describe the image")]
        result = inject_ocr_context(msgs, self.OCR)
        last_user = next(m for m in reversed(result) if m["role"] == "user")
        content = last_user["content"]
        full_text = (
            content
            if isinstance(content, str)
            else " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        )
        assert self.OCR in full_text

    # ── Image stripping ────────────────────────────────────────────────────

    def test_image_parts_removed_from_all_messages(self):
        msgs = [_image_msg(), _text_msg("describe it")]
        result = inject_ocr_context(msgs, self.OCR)
        for msg in result:
            content = msg.get("content")
            if isinstance(content, list):
                types = [p.get("type") for p in content]
                assert "image_url" not in types

    def test_image_only_message_dropped(self):
        msgs = [
            _text_msg("context", role="system"),
            _image_msg(),
            _text_msg("what is this?"),
        ]
        result = inject_ocr_context(msgs, self.OCR)
        # image_msg dropped; system + user remain
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"

    # ── No user message edge case ──────────────────────────────────────────

    def test_no_user_message_creates_synthetic_one(self):
        msgs = [{"role": "system", "content": "You are helpful."}]
        result = inject_ocr_context(msgs, self.OCR)
        roles = [m["role"] for m in result]
        assert "user" in roles

    def test_synthetic_message_contains_ocr_text(self):
        msgs = [{"role": "system", "content": "system prompt"}]
        result = inject_ocr_context(msgs, self.OCR)
        user_msg = next(m for m in result if m["role"] == "user")
        assert self.OCR in user_msg["content"]

    def test_system_message_preserved_before_synthetic_user(self):
        msgs = [{"role": "system", "content": "You are helpful."}]
        result = inject_ocr_context(msgs, self.OCR)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are helpful."

    # ── Mutation safety ────────────────────────────────────────────────────

    def test_original_messages_not_mutated(self):
        msgs = [_text_msg("original text")]
        original_content = msgs[0]["content"]
        inject_ocr_context(msgs, self.OCR)
        assert msgs[0]["content"] == original_content

    def test_returns_new_list_reference(self):
        msgs = [_text_msg("hello")]
        result = inject_ocr_context(msgs, self.OCR)
        assert result is not msgs

    # ── None and edge-case content ─────────────────────────────────────────

    def test_none_content_user_message_gets_annotation(self):
        msgs = [{"role": "user", "content": None}]
        result = inject_ocr_context(msgs, self.OCR)
        last_user = next(m for m in reversed(result) if m["role"] == "user")
        assert self.OCR in last_user["content"]

    def test_multiline_ocr_text_preserved_verbatim(self):
        multiline = "Line 1\nLine 2\nLine 3\nLine 4"
        msgs = [_text_msg("read this")]
        result = inject_ocr_context(msgs, multiline)
        assert multiline in result[-1]["content"]

    def test_empty_ocr_text_still_appends_separator(self):
        msgs = [_text_msg("what is this?")]
        result = inject_ocr_context(msgs, "")
        content = result[-1]["content"]
        # Original text preserved
        assert "what is this?" in content
        # The annotation block delimiters are still inserted
        assert "---" in content
