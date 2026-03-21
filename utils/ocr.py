"""
router-llama / utils/ocr.py

CPU-only OCR using PaddleOCR (PP-OCRv3/v4).

Design
──────
PaddleOCR is a synchronous, CPU-bound library. This module wraps it so that:

  1. The heavy model load happens lazily — only on the first actual OCR call,
     not at import time or process start.  warm_up() is provided so the
     lifespan hook can pre-load the model in the background while the server
     is finishing startup, removing all first-request latency.

  2. Every call to PaddleOCR is dispatched through run_in_executor so the
     FastAPI event loop is never blocked by CPU work.

  3. Both PaddleOCR 2.x (ocr.ocr()) and 3.x (ocr.predict()) APIs are
     supported via runtime detection so a requirements pin change never
     breaks the wrapper.

  4. ImportError is caught at call time and surfaced as a clear RuntimeError
     so the router starts fine without PaddleOCR installed and degrades
     gracefully (OCR disabled → graceful-reject path in image_handler.py).

Known version constraints
──────────────────────────
  paddlepaddle==2.6.2  — last stable 2.x CPU wheel compatible with Python 3.11
  paddleocr==2.7.3     — last 2.x release before paddlex was introduced as a dep
  numpy<2.0            — PaddlePaddle 2.6.x was compiled against the NumPy 1.x
                         C API; NumPy 2.0 changed that API → segfault at model
                         init.  The pin is enforced in requirements.txt.

Multilingual
────────────
PaddleOCR supports 80+ languages via the lang constructor parameter.
Common values for OCR_LANG in .env:

  en          — English (default)
  fr          — French
  german      — German
  latin       — most Western-European scripts (good multilingual catch-all)
  ch          — Simplified Chinese + English
  japan       — Japanese
  korean      — Korean
  arabic      — Arabic
  cyrillic    — Russian / Slavic scripts

Public API
──────────
  OcrBlock                             — one recognised text region
  OcrResult                            — aggregated result of one OCR run
    .empty()                           — canonical "nothing found" value
  OcrProcessor(lang, threshold)        — main entry point
    .warm_up()                         — pre-load model at startup
    .extract_from_bytes(bytes)         — OCR on raw image bytes
    .extract_from_data_url(str)        — OCR on a base64 data: URL
    .extract_from_messages(list)       — scan messages, OCR every image_url part
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

# Matches:  data:image/<fmt>;base64,<payload>
# DOTALL because some clients split long base64 strings across newlines.
_DATA_URL_RE = re.compile(
    r"^data:image/(?P<fmt>[a-zA-Z0-9+.\-]+);base64,(?P<data>.+)$",
    re.DOTALL,
)

# Blocks whose confidence is below this threshold are treated as noise.
_DEFAULT_CONFIDENCE: float = 0.5

# Separator inserted between text from different images in a multi-image request.
_IMAGE_SEPARATOR: str = "\n\n---\n\n"


# ── Data classes ──────────────────────────────────────────────────────────────


@dataclass
class OcrBlock:
    """
    A single recognised text region inside one image.

    Attributes
    ──────────
    text        : The recognised string, stripped of surrounding whitespace.
    confidence  : Recognition confidence in [0, 1].  Blocks below the
                  processor's threshold are filtered out before this object
                  is ever created.
    bbox        : Bounding polygon as returned by PaddleOCR
                  ([[x1,y1],[x2,y2],[x3,y3],[x4,y4]] for 2.x,
                   list-of-points for 3.x).  Kept for downstream use
                  (e.g. highlighting, table extraction in Phase 4).
    """

    text: str
    confidence: float
    bbox: List[Any] = field(default_factory=list)


@dataclass
class OcrResult:
    """
    Aggregated output of one or more OCR calls on a single request.

    Attributes
    ──────────
    text         : Full extracted text.  When multiple images were processed
                   their texts are joined with a ``---`` separator so the LLM
                   can distinguish page boundaries.
    blocks       : Flat list of every OcrBlock from every processed image,
                   in document order.
    has_text     : True when at least one non-empty block was found.
    source_count : Number of images that were processed.
    """

    text: str
    blocks: List[OcrBlock] = field(default_factory=list)
    has_text: bool = False
    source_count: int = 0

    @classmethod
    def empty(cls) -> "OcrResult":
        """Return a canonical empty result (no text found / OCR skipped)."""
        return cls(text="", blocks=[], has_text=False, source_count=0)


# ── Processor ─────────────────────────────────────────────────────────────────


class OcrProcessor:
    """
    Async-safe wrapper around PaddleOCR for CPU inference.

    The PaddleOCR instance is created lazily on first use so startup is fast
    and the model is loaded only when OCR is actually needed.  Call warm_up()
    from the FastAPI lifespan hook to pre-load the model in the background and
    eliminate first-request latency.

    Args
    ────
    lang                : PaddleOCR language code (default ``"en"``).
                          See module docstring for common values.
    confidence_threshold: Minimum recognition confidence in [0, 1].
                          Blocks below this are silently dropped.
                          Default 0.5 — works well for printed text.
                          Lower to ~0.3 for degraded scans.
    """

    def __init__(
        self,
        lang: str = "en",
        confidence_threshold: float = _DEFAULT_CONFIDENCE,
    ) -> None:
        self._lang = lang
        self._threshold = confidence_threshold
        self._ocr: Optional[Any] = None

    # ── Model lifecycle ───────────────────────────────────────────────────────

    def _load_ocr(self) -> Any:
        """
        Synchronous model init — always called inside run_in_executor.

        Raises RuntimeError if PaddleOCR / paddlepaddle are not installed.
        After the first call the instance is cached in self._ocr.
        """
        if self._ocr is not None:
            return self._ocr

        try:
            from paddleocr import PaddleOCR  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. "
                "Install paddlepaddle (CPU) then paddleocr:\n"
                '  pip install "numpy<2.0"\n'
                "  pip install paddlepaddle==2.6.2 "
                "-i https://www.paddlepaddle.org.cn/packages/stable/cpu/\n"
                '  pip install "paddleocr==2.7.3"'
            ) from exc

        logger.info("Loading PaddleOCR model (lang=%s) ...", self._lang)
        self._ocr = PaddleOCR(
            use_angle_cls=True,
            lang=self._lang,
            use_gpu=False,
            show_log=False,
        )
        logger.info("PaddleOCR model ready (lang=%s).", self._lang)
        return self._ocr

    async def warm_up(self) -> None:
        """
        Pre-load the PaddleOCR model at server startup.

        Call this from the FastAPI lifespan hook so the model is already in
        memory before the first real request arrives.  The call is dispatched
        to a thread-pool executor so the event loop is not blocked.

        Errors (e.g. PaddleOCR not installed, wrong numpy ABI) are caught and
        re-raised with a descriptive message so the done-callback in main.py
        can surface them as ERROR log entries instead of silent task failures.
        """
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, self._load_ocr)
            logger.info("PaddleOCR warm-up complete.")
        except RuntimeError:
            # _load_ocr already wraps ImportError with an install hint —
            # re-raise as-is so the caller gets the full message.
            raise
        except Exception as exc:
            # Unexpected errors (bad numpy ABI, SIGILL on old CPU, etc.) get
            # a clear prefix so they stand out in the log.
            raise RuntimeError(
                f"PaddleOCR model failed to load (lang={self._lang}): {exc}"
            ) from exc

    # ── Synchronous OCR helpers (run in executor) ─────────────────────────────

    def _run_ocr_on_array(self, img_array: Any) -> List[OcrBlock]:
        """
        Dispatch to PaddleOCR and return filtered OcrBlock list.

        Supports both PaddleOCR 2.x (ocr()) and 3.x (predict()) APIs via
        runtime detection to remain compatible across version bumps.
        """
        ocr = self._load_ocr()

        # PaddleOCR 3.x uses predict(); 2.x uses ocr().
        if hasattr(ocr, "predict"):
            raw = ocr.predict(img_array)
            return self._parse_v3(raw)

        raw = ocr.ocr(img_array, cls=True)
        return self._parse_v2(raw)

    def _parse_v3(self, results: Any) -> List[OcrBlock]:
        """Parse PaddleOCR 3.x predict() output."""
        blocks: List[OcrBlock] = []
        if not results:
            return blocks

        for item in results:
            if not isinstance(item, dict):
                continue
            text = str(item.get("rec_text") or "").strip()
            confidence = float(item.get("rec_score") or 0.0)
            bbox = item.get("dt_polys") or []
            if text and confidence >= self._threshold:
                blocks.append(OcrBlock(text=text, confidence=confidence, bbox=bbox))

        return blocks

    def _parse_v2(self, results: Any) -> List[OcrBlock]:
        """Parse PaddleOCR 2.x ocr() output."""
        blocks: List[OcrBlock] = []
        if not results:
            return blocks

        for page in results:
            if not page:
                continue
            for line in page:
                if not line or len(line) < 2:
                    continue
                bbox = line[0] or []
                text_conf = line[1]
                if (
                    not text_conf
                    or not isinstance(text_conf, (list, tuple))
                    or len(text_conf) < 2
                ):
                    continue
                text = str(text_conf[0]).strip()
                confidence = float(text_conf[1])
                if text and confidence >= self._threshold:
                    blocks.append(OcrBlock(text=text, confidence=confidence, bbox=bbox))

        return blocks

    # ── Async public interface ─────────────────────────────────────────────────

    async def extract_from_bytes(self, image_bytes: bytes) -> OcrResult:
        """
        Run OCR on raw image bytes (PNG, JPEG, WebP, BMP, TIFF ...).

        The image is decoded with Pillow and converted to a NumPy RGB array
        before being passed to PaddleOCR, which expects BGR or RGB arrays.

        Args:
            image_bytes: Raw bytes of a supported image format.

        Returns:
            OcrResult with extracted text and blocks.
        """
        try:
            import numpy as np  # type: ignore[import]
            from PIL import Image  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "Pillow and numpy are required for OCR image decoding. "
                "They are listed in requirements.txt — reinstall dependencies."
            ) from exc

        try:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_array = np.array(pil_img)
        except Exception as exc:
            logger.warning("OCR: failed to decode image bytes: %s", exc)
            return OcrResult.empty()

        loop = asyncio.get_event_loop()
        try:
            blocks = await loop.run_in_executor(None, self._run_ocr_on_array, img_array)
        except Exception as exc:
            logger.warning("OCR: inference failed: %s", exc)
            return OcrResult.empty()

        text = "\n".join(b.text for b in blocks)
        return OcrResult(
            text=text,
            blocks=blocks,
            has_text=bool(text.strip()),
            source_count=1,
        )

    async def extract_from_data_url(self, data_url: str) -> OcrResult:
        """
        Run OCR on a base64-encoded data URL.

        Accepted format:  ``data:image/<fmt>;base64,<payload>``

        Args:
            data_url: The full data URL string (may contain newlines in the
                      base64 payload — they are stripped before decoding).

        Returns:
            OcrResult, or OcrResult.empty() on parse / decode failure.
        """
        match = _DATA_URL_RE.match(data_url.strip())
        if not match:
            logger.warning(
                "OCR: unrecognised data URL scheme (first 60 chars: %r)",
                data_url[:60],
            )
            return OcrResult.empty()

        # Strip newlines that some clients insert every 76 characters.
        b64_payload = match.group("data").replace("\n", "").replace("\r", "")

        try:
            raw_bytes = base64.b64decode(b64_payload)
        except Exception as exc:
            logger.warning("OCR: base64 decode error: %s", exc)
            return OcrResult.empty()

        return await self.extract_from_bytes(raw_bytes)

    async def extract_from_messages(self, messages: List[dict]) -> OcrResult:
        """
        Find every ``image_url`` content part in *messages* and OCR each one.

        Only ``data:image/...;base64,...`` URLs are processed.  Remote http(s)
        URLs are logged at DEBUG and skipped (Phase 3: proxy fetch them).

        Multiple images are processed sequentially and their texts are joined
        with a ``---`` separator so the LLM can tell pages apart.

        Args:
            messages: OpenAI-style message dicts with content as str or list.

        Returns:
            Merged OcrResult across all images found in the request.
        """
        data_urls: List[str] = []

        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") != "image_url":
                    continue
                url_field = part.get("image_url", {})
                if isinstance(url_field, dict):
                    url = url_field.get("url", "")
                else:
                    url = str(url_field)

                if url.startswith("data:"):
                    data_urls.append(url)
                else:
                    logger.debug(
                        "OCR: skipping non-base64 URL %r (fetch not yet implemented)",
                        url[:60],
                    )

        if not data_urls:
            return OcrResult.empty()

        page_texts: List[str] = []
        all_blocks: List[OcrBlock] = []

        for data_url in data_urls:
            result = await self.extract_from_data_url(data_url)
            all_blocks.extend(result.blocks)
            if result.text.strip():
                page_texts.append(result.text.strip())

        if not page_texts:
            return OcrResult(
                text="",
                blocks=all_blocks,
                has_text=False,
                source_count=len(data_urls),
            )

        combined = (
            page_texts[0] if len(page_texts) == 1 else _IMAGE_SEPARATOR.join(page_texts)
        )

        return OcrResult(
            text=combined,
            blocks=all_blocks,
            has_text=True,
            source_count=len(data_urls),
        )
