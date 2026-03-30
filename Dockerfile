# ─────────────────────────────────────────────────────────────────────────────
# router-llama Dockerfile
#
# Build args:
#   MEMORY_EMBEDDING_MODEL  — HuggingFace model id to pre-download at build time
#                             (default: sentence-transformers/all-MiniLM-L6-v2)
#
#   OCR_LANG                — PaddleOCR language code baked into the image.
#                             Common values: en, fr, german, latin, ch, japan,
#                             korean, arabic, cyrillic.
#                             Use "latin" as a catch-all for Western-European
#                             scripts.  Default: en.
#                             NOTE: uses paddleocr 2.7.3 (2.x API, no paddlex).
#
#   PRELOAD_OCR_MODELS      — Set to "false" to skip the OCR model pre-warm
#                             step at build time (faster build, but first
#                             OCR request will download ~80 MB at runtime).
#                             Default: true.
#
# The model weights are baked into the image so:
#   - First request is instant (no cold download)
#   - Air-gapped / slow-network deploys work after a single docker build
#   - Changing the model requires a rebuild (intentional — keeps image self-contained)
#
# Build examples:
#   docker build .
#   docker build --build-arg OCR_LANG=latin .
#   docker build --build-arg OCR_LANG=fr --build-arg PRELOAD_OCR_MODELS=true .
#   docker build --build-arg MEMORY_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 .
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim-bookworm

# System deps:
#   curl          — healthcheck CMD
#   git           — pip editable installs
#   libgl1        — OpenCV dependency (libGL.so.1) — pulled in by EasyOCR
#   libglib2.0-0  — OpenCV dependency (libgthread-2.0.so.0)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Python dependencies
# Separate layer so code changes don't invalidate the pip cache.
# ─────────────────────────────────────────────────────────────────────────────
COPY requirements.txt .

# ── Step 1: upgrade pip ───────────────────────────────────────────────────────
RUN pip install --no-cache-dir --upgrade pip

# ── Step 2: NumPy pin (MUST come before paddlepaddle) ─────────────────────────
# PaddlePaddle 2.6.x was compiled against the NumPy 1.x C API.
# NumPy 2.0 (released Jun 2024) changed that API in a breaking way:
# loading the paddle C extension at model-init time causes a segfault.
# Pinning numpy<2.0 here ensures pip resolves a compatible version before
# the paddle wheel is installed and before requirements.txt is processed.
RUN pip install --no-cache-dir "numpy<2.0"

# ── Step 3: PaddlePaddle CPU ──────────────────────────────────────────────────
# Must be installed BEFORE paddleocr and AFTER the numpy pin above.
# The CPU wheel is hosted on Baidu's package index (not standard PyPI).
#
# Version pin rationale:
#   paddlepaddle 3.x + paddleocr 3.x → hard dep on paddlex → imports
#   langchain.docstore.document (removed in langchain >= 0.1) → ImportError.
#   paddlepaddle 2.6.2 is the last stable 2.x CPU wheel for Python 3.8–3.11.
RUN pip install --no-cache-dir \
    paddlepaddle==2.6.2 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# ── Step 4: PaddleOCR + remaining Python deps ─────────────────────────────────
# paddleocr 2.7.3 is the last 2.x release before paddlex was introduced.
# It reuses the paddlepaddle already installed above.
# DO NOT upgrade to 3.x without auditing the paddlex/langchain dep chain.
#
# NOTE: paddleocr 2.7.3 has transitive dependencies (e.g. opencv-contrib-python)
# that pull numpy back up to 2.x, which breaks the paddlepaddle 2.6.x C extension
# (compiled against the NumPy 1.x ABI).  We force-reinstall numpy<2.0 immediately
# after paddleocr so the pin is restored before any runtime import occurs.
RUN pip install --no-cache-dir "paddleocr==2.7.3" \
    && pip install --no-cache-dir --force-reinstall "numpy<2.0" \
    && pip install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Pre-download embedding model weights into the image
# HuggingFace stores files under /root/.cache/huggingface by default.
# We keep that path so langchain-huggingface / sentence-transformers find it
# without any extra configuration.
#
# For sentence-transformers models no special flags are needed.
# For Lajavaness bilingual models trust_remote_code=True is required, but those
# are currently disabled (transformers.onnx removed in >=4.40 — see patch below).
# The snapshot_download call is equivalent to what MemoryManager does at runtime
# — doing it here moves the latency to build time.
# ─────────────────────────────────────────────────────────────────────────────
ARG MEMORY_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG OCR_LANG=en
ARG PRELOAD_OCR_MODELS=true
# NOTE: these three ARGs are the single source of truth — do not re-declare below.

# ── Pre-downloaded HuggingFace model cache (optional but recommended) ──────────
# Run `python scripts/pull_model.py` on the host first to populate model_cache/.
# The COPY brings the HF hub directory layout straight into the image so the
# RUN below finds the model already present and skips the network fetch entirely.
# If model_cache/ is empty (first build or CI), the download runs as usual.
COPY model_cache/ /root/.cache/huggingface/hub/

# ── Pre-downloaded PaddleOCR model cache (optional but recommended) ────────────
# Run `python scripts/pull_ocr_models.py` on the host first to populate
# paddle_model_cache/.  The COPY brings the PaddleOCR whl/ directory layout
# straight into PADDLE_HOME so the PRELOAD step below detects the models and
# skips the network fetch entirely (~16 MB saved per build).
# If paddle_model_cache/ is empty (first build or CI), the download runs as usual.
COPY paddle_model_cache/ /root/.paddleocr/

# Comments are not allowed inside a multi-line ENV instruction — Docker would
# try to parse them as key=value pairs and fail.  Keep all explanations here,
# above the ENV block.
#
#   TOKENIZERS_PARALLELISM=false  — suppresses the HuggingFace tokenizers
#                                   parallelism warning in a single-process container
#   PYTHONUNBUFFERED=1            — keeps Python output unbuffered so logs appear
#                                   immediately in `docker logs`
#   HF_HOME                       — predictable HuggingFace cache location inside the image
#   PADDLE_HOME                   — PaddleOCR model cache; baked in when
#                                   PRELOAD_OCR_MODELS=true so cold-start downloads
#                                   never happen in production
ENV MEMORY_EMBEDDING_MODEL=${MEMORY_EMBEDDING_MODEL} \
    OCR_LANG=${OCR_LANG} \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    PADDLE_HOME=/root/.paddleocr

RUN python - << 'PYEOF'
import os, pathlib, glob
from huggingface_hub import snapshot_download

model_id = os.environ["MEMORY_EMBEDDING_MODEL"]
hf_home  = os.environ.get("HF_HOME", "/root/.cache/huggingface")
hub_dir  = pathlib.Path(hf_home) / "hub"

# Check whether scripts/pull_model.py already populated the cache.
# HF hub stores snapshots under  hub/models--<org>--<name>/snapshots/<hash>/
hub_key      = "models--" + model_id.replace("/", "--")
snapshots    = hub_dir / hub_key / "snapshots"
already_here = (
    snapshots.is_dir()
    and any(
        any(snap.iterdir())
        for snap in snapshots.iterdir()
        if snap.is_dir()
    )
) if snapshots.is_dir() else False

if already_here:
    print(f"✓ Model already in layer cache ({hub_key}) — skipping download.")
else:
    print(f"↓ Pre-downloading embedding model: {model_id}")
    snapshot_download(
        repo_id=model_id,
        cache_dir=str(hub_dir),
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )
    print(f"✓ Done: {model_id}")
PYEOF

# Patch Lajavaness bilingual model config.py — it imports transformers.onnx which
# was removed in transformers>=4.40. The import is unused at inference time so we
# replace it with a no-op. This keeps us on a current transformers version while
# still supporting the bilingual model's custom architecture if re-enabled later.
#
# BUG FIX: the previous version searched $HF_HOME/modules/transformers_modules/
# which is only populated when the model is *imported* (not when snapshot_download
# runs). We now search $HF_HOME/hub/ (the raw downloaded snapshot) so the source
# files are patched before transformers ever copies them into its module cache.
RUN python - << 'PYEOF'
import os, glob, pathlib

hf_home = os.environ.get("HF_HOME", "/root/.cache/huggingface")

# Search both the raw hub snapshot (populated by snapshot_download) and the
# transformers module cache (populated on first import) so the patch is applied
# regardless of which build stage has already run.
search_patterns = [
    f"{hf_home}/hub/**/*.py",
    f"{hf_home}/modules/transformers_modules/**/*.py",
]

patched_count = 0
for pattern in search_patterns:
    for config_path in glob.glob(pattern, recursive=True):
        text = pathlib.Path(config_path).read_text()
        if "from transformers.onnx import OnnxConfig" in text:
            patched = text.replace(
                "from transformers.onnx import OnnxConfig",
                "# patched by Dockerfile: transformers.onnx removed in >=4.40\n"
                "class OnnxConfig: pass",
            )
            pathlib.Path(config_path).write_text(patched)
            print(f"Patched: {config_path}")
            patched_count += 1

if patched_count == 0:
    print("No transformers.onnx imports found — nothing to patch (expected for non-Lajavaness models).")
PYEOF

# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Pre-download PaddleOCR models (optional, controlled by build arg)
#
# PaddleOCR downloads the detection + recognition models on first use and
# caches them under $PADDLE_HOME.  Doing this at build time means:
#   - Zero cold-start download in production
#   - Air-gapped deployments work out of the box after a single docker build
#
# Fast path (recommended):
#   Run `python scripts/pull_ocr_models.py` on the host to populate
#   paddle_model_cache/.  The COPY above brings those weights into PADDLE_HOME
#   before this step runs, so the Python block below detects them and skips
#   the network fetch entirely — models are baked in as a filesystem layer.
#
# Slow path (first build / CI):
#   paddle_model_cache/ is empty → models are downloaded from the network here.
#
# Set PRELOAD_OCR_MODELS=false to skip entirely (faster CI builds).
# The server will download models on the first OCR request instead; they are
# then persisted in the paddle-cache Docker volume across restarts.
#
# Model sizes (approximate, PP-OCRv3):
#   Detection model  : ~4 MB
#   Recognition model: ~11 MB  (per language)
#   Angle classifier : ~1 MB
# ─────────────────────────────────────────────────────────────────────────────
# PRELOAD_OCR_MODELS and OCR_LANG are already declared above — no re-declaration needed.

# ── Write the OCR pre-warm helper to a temp script ────────────────────────────
# Kept in a separate RUN so the heredoc doesn't interact with the shell
# if/else construct in the step below — a well-known Dockerfile quoting trap.
RUN python3 - << 'PYEOF'
import pathlib
pathlib.Path("/tmp/preload_ocr.py").write_text("""\
import os, pathlib

lang        = os.environ.get("OCR_LANG", "en")
paddle_home = pathlib.Path(os.environ.get("PADDLE_HOME", "/root/.paddleocr"))
det_dir     = paddle_home / "whl" / "det"
rec_dir     = paddle_home / "whl" / "rec"
already     = (
    det_dir.is_dir() and rec_dir.is_dir()
    and any(det_dir.rglob("*.pdmodel"))
    and any(rec_dir.rglob("*.pdmodel"))
)

print(f"PADDLE_HOME : {paddle_home}")
print(f"OCR lang    : {lang}")

if already:
    print("\\u2713 PaddleOCR models already in layer cache (paddle_model_cache/) \\u2014 skipping download.")
else:
    print("\\u2193 Pre-downloading PaddleOCR models (network) ...")
    from paddleocr import PaddleOCR
    PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=False, show_log=False)
    print(f"\\u2713 PaddleOCR models ready: lang={lang}")
""")
PYEOF

RUN if [ "${PRELOAD_OCR_MODELS}" = "true" ]; then \
        python3 /tmp/preload_ocr.py; \
    else \
        echo "Skipping PaddleOCR model pre-download (PRELOAD_OCR_MODELS=false)."; \
    fi

# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Application code
# Copied last so that model/code edits don't force a re-download of weights.
# ─────────────────────────────────────────────────────────────────────────────
COPY . .

EXPOSE 8000

# Healthcheck — hits the /health endpoint every 30 s
# Allows docker compose depends_on: condition: service_healthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

# Entry point is main.py (renamed from app.py) — avoids Python resolving "app"
# as the app/ package instead of the module, which caused:
#   "Attribute 'app' not found in module 'app'"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
