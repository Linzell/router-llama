"""
tests/conftest.py

Pytest configuration shared by all test modules.

Responsibilities
────────────────
1. sys.path — Insert the project root (the directory that contains utils/,
   models/, routers/, etc.) at position 0 so that every test can do:

       from utils.content_type import ContentType
       from utils.ocr import OcrProcessor
       from routers.image_handler import inject_ocr_context

   without needing an installed package or a PYTHONPATH export.
   This makes `pytest` work correctly when invoked from any directory:

       # from the project root (most common)
       pytest tests/

       # from the tests/ subdirectory
       cd tests && pytest .

       # from an arbitrary CI working-directory
       pytest /abs/path/to/router-llama/tests/

2. asyncio_mode — pytest-asyncio is configured to "auto" in pytest.ini so
   every async test function / method is treated as a coroutine test
   automatically, without needing @pytest.mark.asyncio on each one.
   This file itself does not set that; it is declared in pytest.ini.
   (Keeping the two concerns separate makes each file self-documenting.)
"""

from __future__ import annotations

import os
import sys

# ── Project-root on sys.path ──────────────────────────────────────────────────
# __file__ is  <project_root>/tests/conftest.py
# parent is    <project_root>/tests/
# parent.parent is <project_root>/          ← what we want on sys.path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
