#!/usr/bin/env python3
"""
scripts/pull_model.py
─────────────────────────────────────────────────────────────────────────────
Pre-download the HuggingFace embedding model into ./model_cache/ so that
Docker builds never hit the network (unless the model actually changes).

Usage:
    python scripts/pull_model.py
    MEMORY_EMBEDDING_MODEL=Lajavaness/bilingual-embedding-small python scripts/pull_model.py

The model is saved using the standard HuggingFace hub cache layout:
    model_cache/
    └── models--<org>--<name>/
        ├── blobs/
        ├── refs/
        └── snapshots/
            └── <commit-hash>/
                ├── config.json
                ├── tokenizer.json
                └── ...

The Dockerfile then does:
    COPY model_cache/ /root/.cache/huggingface/hub/

and skips the snapshot_download call when the directory is already populated.

Add to .gitignore:
    model_cache/

Re-run this script only when you change MEMORY_EMBEDDING_MODEL in config.yml.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

# ── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Files that are only needed for training / alternative frameworks —
# excluding them keeps the cache lean without affecting inference.
IGNORE_PATTERNS = [
    "*.msgpack",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "onnx/",
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _cache_dir(project_root: pathlib.Path) -> pathlib.Path:
    return project_root / "model_cache"


def _hub_key(model_id: str) -> str:
    """Convert 'org/model' → 'models--org--model' (HF hub directory naming)."""
    return "models--" + model_id.replace("/", "--")


def _is_cached(model_id: str, cache: pathlib.Path) -> bool:
    """Return True when at least one snapshot directory exists and is non-empty."""
    snapshots = cache / _hub_key(model_id) / "snapshots"
    if not snapshots.is_dir():
        return False
    for snap in snapshots.iterdir():
        if snap.is_dir() and any(snap.iterdir()):
            return True
    return False


# ── Main ──────────────────────────────────────────────────────────────────────


def pull(model_id: str, force: bool = False) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "ERROR: huggingface_hub is not installed.\n"
            "Run:  pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    project_root = pathlib.Path(__file__).resolve().parent.parent
    cache = _cache_dir(project_root)
    cache.mkdir(exist_ok=True)

    # Keep a .gitkeep so the directory is tracked even when empty.
    (cache / ".gitkeep").touch()

    if not force and _is_cached(model_id, cache):
        print(
            f"✓ Model already cached — nothing to download.\n"
            f"  {cache / _hub_key(model_id)}\n"
            f"\n"
            f"  Pass --force to re-download."
        )
        return

    print(f"↓ Downloading  : {model_id}")
    print(f"  Cache dir    : {cache}")
    print(f"  Ignoring     : {', '.join(IGNORE_PATTERNS)}")
    print()

    local_path = snapshot_download(
        repo_id=model_id,
        cache_dir=str(cache),
        ignore_patterns=IGNORE_PATTERNS,
    )

    print()
    print(f"✓ Saved to: {local_path}")
    print()
    print("Next steps:")
    print("  docker compose build api        # uses local cache — no download")
    print("  docker compose up -d            # start the stack")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-download the embedding model into ./model_cache/.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MEMORY_EMBEDDING_MODEL", DEFAULT_MODEL),
        help=(
            f"HuggingFace model id to download "
            f"(default: $MEMORY_EMBEDDING_MODEL or {DEFAULT_MODEL})"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model is already cached.",
    )
    args = parser.parse_args()
    pull(model_id=args.model, force=args.force)


if __name__ == "__main__":
    main()
