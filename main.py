"""
router-llama / main.py
Entry point for the FastAPI application.

Key design decisions
────────────────────
- MemoryManager and LLMRouter pool are created ONCE inside the lifespan and
  stored on app.state so every router can share the same instances.
  Module-level globals caused two separate objects (one thrown away).

- Settings reads MODEL_ENDPOINT_N dynamically (N = 1..9) instead of hard-wiring
  MODEL_ENDPOINT_1 / MODEL_ENDPOINT_2, so adding a new model in .env is enough.

- DEFAULT_MODEL is 0-based. The old compose file shipped DEFAULT_MODEL=1 which
  pointed at MODEL_ENDPOINT_2 (empty) → ValueError at startup.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from models.capability import CapabilityRegistry, ModelCapability
from models.llm import LLMRouter
from models.memory import MemoryManager
from pydantic import field_validator
from pydantic_settings import BaseSettings
from routers.chat import router as chat_router
from utils.ocr import OcrProcessor

# ── Settings ──────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    # Infrastructure
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379
    QDRANT_HOST: str = "qdrant"
    QDRANT_PORT: int = 6333

    # Routing — 0-based index into the MODEL_ENDPOINT_N list
    DEFAULT_MODEL: int = 0

    # API
    API_PORT: int = 8000
    API_DEBUG: bool = False

    # Memory
    MAX_CONVERSATION_HISTORY: int = 10
    MEMORY_CHUNK_SIZE: int = 500
    MEMORY_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # OCR — PaddleOCR CPU inference for image-to-text extraction.
    # Set OCR_ENABLED=false to disable OCR entirely (e.g. low-RAM deployments).
    # OCR_LANG accepts any PaddleOCR language code: en, fr, german, latin,
    # ch, japan, korean, arabic, cyrillic, ...  Use "latin" as a catch-all for
    # most Western-European scripts.
    OCR_ENABLED: bool = True
    OCR_LANG: str = "latin"
    OCR_CONFIDENCE_THRESHOLD: float = 0.5
    # Set OCR_WARMUP=false to skip model pre-load at startup (saves ~4 s but
    # adds latency to the first OCR request).
    OCR_WARMUP: bool = True

    # Vision model endpoint (Phase 3 — leave empty until a vision LLM is deployed)
    # When set, image requests are routed here instead of going through OCR.
    VISION_MODEL_ENDPOINT: Optional[str] = None

    @field_validator("DEFAULT_MODEL", mode="before")
    @classmethod
    def _default_model_non_negative(cls, v: int) -> int:
        if int(v) < 0:
            raise ValueError("DEFAULT_MODEL must be >= 0")
        return int(v)

    @property
    def model_endpoints(self) -> list[str]:
        """
        Collect MODEL_ENDPOINT_1 … MODEL_ENDPOINT_9 from the environment,
        skipping empty / unset values.  Order is preserved (1-based env vars
        map to 0-based list indices consumed by LLMRouter).
        """
        endpoints: list[str] = []
        for i in range(1, 10):
            val = os.getenv(f"MODEL_ENDPOINT_{i}", "").strip()
            if val:
                endpoints.append(val)
        return endpoints

    class Config:
        env_file = ".env"
        extra = "ignore"  # silently ignore MODEL_ENDPOINT_N keys in pydantic


settings = Settings()


# ── Lifespan ──────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Create shared singletons and attach them to app.state.
    Routers access them via request.app.state.memory / .llm_pool / .settings
    and the new .capability_registry / .ocr singletons.
    """
    endpoints = settings.model_endpoints
    if not endpoints:
        raise RuntimeError(
            "No model endpoints found. "
            "Set at least MODEL_ENDPOINT_1=http://host:port in .env"
        )

    if settings.DEFAULT_MODEL >= len(endpoints):
        raise RuntimeError(
            f"DEFAULT_MODEL={settings.DEFAULT_MODEL} is out of range — "
            f"only {len(endpoints)} endpoint(s) configured (0-based index)."
        )

    # One MemoryManager shared across all requests
    memory_manager = MemoryManager(
        redis_host=settings.REDIS_HOST,
        redis_port=settings.REDIS_PORT,
        qdrant_host=settings.QDRANT_HOST,
        qdrant_port=settings.QDRANT_PORT,
        embedding_model=settings.MEMORY_EMBEDDING_MODEL,
        max_history=settings.MAX_CONVERSATION_HISTORY,
    )
    await memory_manager.initialize()

    # Pool of LLMRouter instances — one per configured endpoint
    llm_pool: list[LLMRouter] = [
        LLMRouter(endpoint=url, index=i) for i, url in enumerate(endpoints)
    ]

    # ── CapabilityRegistry ────────────────────────────────────────────────────
    # Phase 1: every MODEL_ENDPOINT_N is registered as a CHAT endpoint.
    # Phase 3: set VISION_MODEL_ENDPOINT in .env to register a vision endpoint.
    capability_registry = CapabilityRegistry()
    for i, url in enumerate(endpoints):
        capability_registry.register(url, {ModelCapability.CHAT}, index=i)

    if settings.VISION_MODEL_ENDPOINT:
        vision_url = settings.VISION_MODEL_ENDPOINT.strip()
        # Vision model is outside the regular pool — assign a synthetic index.
        vision_index = len(endpoints)
        capability_registry.register(
            vision_url,
            {ModelCapability.CHAT, ModelCapability.VISION},
            index=vision_index,
        )
        print(f"✓ Vision model endpoint registered: {vision_url}")

    # ── OcrProcessor ──────────────────────────────────────────────────────────
    ocr_processor: Optional[OcrProcessor] = None
    if settings.OCR_ENABLED:
        ocr_processor = OcrProcessor(
            lang=settings.OCR_LANG,
            confidence_threshold=settings.OCR_CONFIDENCE_THRESHOLD,
        )
        if settings.OCR_WARMUP:
            # Pre-load the PaddleOCR model in the background so the first
            # OCR request has no cold-start latency.
            asyncio.create_task(ocr_processor.warm_up())
        print(
            f"✓ OCR enabled (lang={settings.OCR_LANG}, "
            f"threshold={settings.OCR_CONFIDENCE_THRESHOLD})"
        )
    else:
        print("  OCR disabled (OCR_ENABLED=false)")

    app.state.memory = memory_manager
    app.state.llm_pool = llm_pool
    app.state.settings = settings
    app.state.capability_registry = capability_registry
    app.state.ocr = ocr_processor

    print(f"✓ {len(llm_pool)} model endpoint(s) registered")
    print(
        f"✓ Default model: [{settings.DEFAULT_MODEL}] → {endpoints[settings.DEFAULT_MODEL]}"
    )
    print(f"✓ Embedding model: {settings.MEMORY_EMBEDDING_MODEL}")
    print(f"✓ Capability registry: {capability_registry.summary()}")

    yield

    await memory_manager.close()


# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Router Llama API",
    description=(
        "Single entry point for llama.cpp inference with "
        "Redis short-term memory and Qdrant long-term semantic memory."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Routes are fully qualified in chat.py (/v1/... and /api/v1/...)
# so no prefix is needed here.
app.include_router(chat_router, tags=["chat"])


@app.get("/", tags=["meta"])
async def root():
    return {"message": "Router Llama API — memory-enhanced LLM router"}


@app.get("/health", tags=["meta"])
async def health_check(request: Request):
    pool: list[LLMRouter] = request.app.state.llm_pool
    s: Settings = request.app.state.settings
    registry: CapabilityRegistry = request.app.state.capability_registry
    ocr: Optional[OcrProcessor] = request.app.state.ocr
    return {
        "status": "healthy",
        "models": len(pool),
        "default_model": s.DEFAULT_MODEL,
        "embedding_model": s.MEMORY_EMBEDDING_MODEL,
        "ocr": {
            "enabled": ocr is not None,
            "lang": s.OCR_LANG if ocr else None,
        },
        "capabilities": registry.summary(),
    }


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=settings.API_PORT,
        reload=settings.API_DEBUG,
    )
