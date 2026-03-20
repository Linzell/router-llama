#!/usr/bin/env python3
"""
scripts/pull_ocr_models.py
──────────────────────────────────────────────────────────────────────────────
Pre-download PaddleOCR model weights into ./paddle_model_cache/ using only
Python stdlib (urllib + tarfile).  No paddle, no paddleocr, no pip install
required on the host.

This mirrors exactly what PaddleOCR.__init__() does at first use in
paddleocr 2.7.3: it downloads three tarballs (det, rec, cls) from the
Baidu CDN and extracts them under ~/.paddleocr/whl/.  We replicate that
layout in ./paddle_model_cache/ so the Dockerfile's

    COPY paddle_model_cache/ /root/.paddleocr/

brings the weights into the image before the PRELOAD step runs.

Usage
─────
    python scripts/pull_ocr_models.py               # default lang=latin
    python scripts/pull_ocr_models.py --lang en
    python scripts/pull_ocr_models.py --lang latin --force
    OCR_LANG=latin python scripts/pull_ocr_models.py

Re-run whenever OCR_LANG changes (det/cls are shared, rec is per-language).
──────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tarfile
import urllib.request
from typing import NamedTuple

DEFAULT_LANG = "latin"
_CDN = "https://paddleocr.bj.bcebos.com"


class _Model(NamedTuple):
    url: str
    subdir: str  # relative to paddle_model_cache/


_CLS = _Model(
    url=f"{_CDN}/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar",
    subdir="whl/cls",
)

_DET = {
    "en": _Model(f"{_CDN}/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar",         "whl/det/en"),
    "ml": _Model(f"{_CDN}/PP-OCRv3/multilingual/Multilingual_PP-OCRv3_det_infer.tar", "whl/det/ml"),
    "ch": _Model(f"{_CDN}/PP-OCRv3/chinese/ch_PP-OCRv3_det_infer.tar",          "whl/det/ch"),
}

_REC = {
    "en":       _Model(f"{_CDN}/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar",               "whl/rec/en"),
    "latin":    _Model(f"{_CDN}/PP-OCRv3/multilingual/latin_PP-OCRv3_rec_infer.tar",        "whl/rec/latin"),
    "ch":       _Model(f"{_CDN}/PP-OCRv3/chinese/ch_PP-OCRv3_rec_infer.tar",                "whl/rec/ch"),
    "japan":    _Model(f"{_CDN}/PP-OCRv3/multilingual/japan_PP-OCRv3_rec_infer.tar",        "whl/rec/japan"),
    "korean":   _Model(f"{_CDN}/PP-OCRv3/multilingual/korean_PP-OCRv3_rec_infer.tar",       "whl/rec/korean"),
    "arabic":   _Model(f"{_CDN}/PP-OCRv4/multilingual/arabic_PP-OCRv4_rec_infer.tar",       "whl/rec/arabic"),
    "cyrillic": _Model(f"{_CDN}/PP-OCRv3/multilingual/cyrillic_PP-OCRv3_rec_infer.tar",     "whl/rec/cyrillic"),
}

_LATIN_ALIASES = {
    "af","az","bs","cs","cy","da","de","german","es","et","fr","ga","hr","hu",
    "id","is","it","ku","la","lt","lv","mi","ms","mt","nl","no","oc","pi","pl",
    "pt","ro","rs_latin","sk","sl","sq","sv","sw","tl","tr","uz","vi",
}
_CH_ALIASES    = {"ch_sim", "ch_tra", "chinese_cht"}
_ML_DET_LANGS  = {"japan", "korean", "arabic", "cyrillic"}


def _normalise(lang: str):
    """Return (rec_lang, det_lang) for a user-facing language code."""
    lang = lang.lower().strip()
    if lang in _LATIN_ALIASES: return "latin", "en"
    if lang in _CH_ALIASES:    return "ch",    "ch"
    if lang == "en":           return "en",    "en"
    if lang == "latin":        return "latin", "en"
    if lang in _ML_DET_LANGS:  return lang,    "ml"
    print(f"  ⚠ Unknown lang {lang!r} — falling back to latin/en", file=sys.stderr)
    return "latin", "en"


def _cache_dir(project_root: pathlib.Path) -> pathlib.Path:
    return project_root / "paddle_model_cache"


def _is_cached(cache: pathlib.Path) -> bool:
    det = cache / "whl" / "det"
    rec = cache / "whl" / "rec"
    if not det.is_dir() or not rec.is_dir():
        return False
    return any(det.rglob("*.pdmodel")) and any(rec.rglob("*.pdmodel"))


def _download(url: str, dest_dir: pathlib.Path) -> None:
    """Download *url* and extract the tarball into *dest_dir*."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.split("/")[-1]
    print(f"  ↓ {name}")
    with urllib.request.urlopen(url) as resp:
        with tarfile.open(fileobj=resp, mode="r|*") as tf:
            tf.extractall(path=dest_dir)
    print(f"    → {dest_dir}/")


def pull(lang: str = DEFAULT_LANG, force: bool = False) -> None:
    project_root = pathlib.Path(__file__).resolve().parent.parent
    cache = _cache_dir(project_root)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / ".gitkeep").touch()

    if not force and _is_cached(cache):
        print(
            f"✓ PaddleOCR models already cached — nothing to download.\n"
            f"  {cache}\n\n"
            f"  Pass --force to re-download.\n\n"
            f"Next steps:\n"
            f"  docker compose build api"
        )
        return

    rec_lang, det_lang = _normalise(lang)

    print(f"↓ Downloading PaddleOCR models")
    print(f"  lang={lang!r}  →  rec_lang={rec_lang!r}, det_lang={det_lang!r}")
    print(f"  cache: {cache}")
    print()

    det_model = _DET[det_lang]
    rec_model = _REC[rec_lang]

    _download(_CLS.url,       cache / _CLS.subdir)
    _download(det_model.url,  cache / det_model.subdir)
    _download(rec_model.url,  cache / rec_model.subdir)

    total_mb = sum(
        f.stat().st_size for f in cache.rglob("*") if f.is_file()
    ) / (1024 * 1024)

    print()
    print(f"✓ Done — {total_mb:.0f} MB written to {cache}")
    print()
    print("Next steps:")
    print("  docker compose build api   # COPY bakes models — no network fetch")
    print("  docker compose up -d")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-download PaddleOCR models into ./paddle_model_cache/ (stdlib only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Common language values:\n"
            "  latin     — Western-European scripts (default, best catch-all)\n"
            "  en        — English\n"
            "  fr/de/es  — aliased to latin\n"
            "  ch        — Simplified Chinese + English\n"
            "  japan     — Japanese\n"
            "  korean    — Korean\n"
            "  arabic    — Arabic\n"
            "  cyrillic  — Russian / Slavic\n"
        ),
    )
    parser.add_argument(
        "--lang",
        default=os.environ.get("OCR_LANG", DEFAULT_LANG),
        metavar="LANG",
        help=f"PaddleOCR language code (default: $OCR_LANG or {DEFAULT_LANG!r}).",
    )
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if already cached.")
    args = parser.parse_args()
    pull(lang=args.lang, force=args.force)


if __name__ == "__main__":
    main()
