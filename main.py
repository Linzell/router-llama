"""
router-llama / main.py
Entry point for the FastAPI application.

Startup OCR / PaddleOCR notes
──────────────────────────────
warm_up() is fired as a background asyncio task so it does not block the
server from accepting requests.  A done-callback (_ocr_warmup_done) is
attached to the task so any exception (e.g. PaddleOCR not installed, bad
numpy ABI) is immediately logged at ERROR level instead of being silently
dropped as an "unawaited task exception".  This makes "no paddle on start"
failures visible in the startup output.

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
from tools import ToolRegistry
from utils.ocr import OcrProcessor

# ── OCR warm-up callback ──────────────────────────────────────────────────────


def _ocr_warmup_done(task: asyncio.Task) -> None:
    """
    Callback attached to the OCR warm-up background task.

    asyncio tasks that raise without being awaited produce a
    "Task exception was never retrieved" warning that is easy to miss.
    This callback promotes any exception to a proper ERROR log entry so
    PaddlePaddle / PaddleOCR failures are immediately visible at startup.

    On failure, ``app.state.ocr`` is reset to None so subsequent image
    requests fall back to the graceful "no OCR available" response instead
    of repeatedly hitting the broken processor instance.
    """
    exc = task.exception() if not task.cancelled() else None
    if exc is not None:
        import logging as _logging

        _logging.getLogger(__name__).error(
            "PaddleOCR warm-up FAILED — OCR will be unavailable. Cause: %s: %s",
            type(exc).__name__,
            exc,
        )
        # Disable the processor so future requests use the graceful fallback
        # path instead of calling extract_from_messages() on a broken instance.
        app.state.ocr = None
    else:
        import logging as _logging

        _logging.getLogger(__name__).info("PaddleOCR warm-up complete ✓")


# ── Settings ──────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    # Infrastructure
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379
    QDRANT_HOST: str = "qdrant"
    QDRANT_PORT: int = 6333
    QDRANT_API_KEY: Optional[str] = None

    # Routing — 0-based index into the MODEL_ENDPOINT_N list
    DEFAULT_MODEL: int = 0

    # API
    API_PORT: int = 8000
    API_DEBUG: bool = False

    # Memory
    MAX_CONVERSATION_HISTORY: int = 7
    MEMORY_CHUNK_SIZE: int = 500
    MEMORY_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Cost estimation — price per 1 000 000 tokens.
    # Default 0.0 = free (local model). Set to cloud reference pricing to
    # evaluate savings vs hosted APIs:
    #   GPT-4o      : input=2.50   output=10.00
    #   GPT-4o-mini : input=0.15   output=0.60
    #   Claude 3.5  : input=3.00   output=15.00
    COST_INPUT_PER_M_TOKENS: float = 0.0
    COST_OUTPUT_PER_M_TOKENS: float = 0.0
    COST_CURRENCY: str = "USD"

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

    # CORS — allowed cross-origin request origins.
    # Wildcard ("*") is safe only for fully private/internal deployments where
    # credentials (cookies, Authorization headers) are NOT required.  Browsers
    # reject the combination allow_origins=["*"] + allow_credentials=True per
    # the CORS specification, so allow_credentials is set to True only when
    # specific origins are listed (see middleware setup below).
    # To allow credentialed cross-origin requests, set CORS_ORIGINS in .env:
    #   CORS_ORIGINS=http://localhost:3000,https://myapp.example.com
    CORS_ORIGINS: list[str] = ["*"]

    # Skills system - enable/disable loading 1300+ skills at startup
    SKILLS_ENABLED: bool = True
    # Max skills to load at startup (0 = all, for development only)
    # In production, keep this small to avoid 502 errors from huge prompts
    MAX_SKILLS_LOADED: int = 30
    # Filter to keep only top useful skills (by name pattern)
    # Empty = all allowed. Patterns are checked with "in" (partial match)
    SKILLS_ALLOWLIST: str = ""

    # Evaluation sampling rate for real-time eval hooks (0.0-1.0).
    # 1.0 = evaluate every exchange, 0.3 = ~30% of plain exchanges.
    # Tool-using exchanges are always evaluated regardless of this setting.
    EVAL_SAMPLE_RATE: float = 0.3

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

    @property
    def model_names(self) -> list[Optional[str]]:
        """
        Collect MODEL_NAME_1 … MODEL_NAME_9 from the environment.
        Returns None for any unset variable (uses default in LLMRouter).
        """
        names: list[Optional[str]] = []
        for i in range(1, 10):
            val = os.getenv(f"MODEL_NAME_{i}", "").strip()
            names.append(val or None)
        return names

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
    # Configure root logger so all application loggers (chat, eval, tools, …)
    # inherit INFO level.  uvicorn --log-level only sets its own loggers.
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="[%(asctime)s] [%(levelname)8s] %(name)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    endpoints = settings.model_endpoints
    model_names = settings.model_names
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

    # Pool of LLMRouter instances — one per configured endpoint
    llm_pool: list[LLMRouter] = [
        LLMRouter(endpoint=url, index=i, model_name=model_names[i])
        for i, url in enumerate(endpoints)
    ]

    # One MemoryManager shared across all requests (uses first LLM for fact extraction)
    memory_manager = MemoryManager(
        redis_host=settings.REDIS_HOST,
        redis_port=settings.REDIS_PORT,
        qdrant_host=settings.QDRANT_HOST,
        qdrant_port=settings.QDRANT_PORT,
        qdrant_api_key=settings.QDRANT_API_KEY,
        embedding_model=settings.MEMORY_EMBEDDING_MODEL,
        max_history=settings.MAX_CONVERSATION_HISTORY,
        llm=llm_pool[0] if llm_pool else None,
    )
    await memory_manager.initialize()
    # Start background consolidation: prune decayed memories + promote insights.
    # Runs every hour (3600s). First run after 30s warm-up delay.
    await memory_manager.start_consolidation_scheduler(interval_seconds=3600)

    # ── Agent Routing Memory ──────────────────────────────────────────────────
    # Shares the same Qdrant instance and embedding model as conversation memory.
    # Stores agent dispatch outcomes to bias future routing decisions.
    agent_routing_memory = None
    try:
        from models.agent_memory import AgentRoutingMemory

        embeddings = memory_manager._get_embeddings()
        vector_dim = memory_manager._vector_dim(embeddings)

        async def _embed_text(text: str):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, embeddings.embed_query, text)

        agent_routing_memory = AgentRoutingMemory(
            qdrant_async=memory_manager._qdrant_async,
            embed_fn=_embed_text,
            vector_dim=vector_dim,
        )
        await agent_routing_memory.initialize()
        stats = await agent_routing_memory.stats()
        print(f"✓ AgentRoutingMemory: {stats.get('points_count', 0)} past outcomes")
    except Exception as e:
        print(f"  ✗ Agent routing memory disabled — {e}")
        agent_routing_memory = None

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

    # ── ToolRegistry ──────────────────────────────────────────────────────────
    # Initialize tool registry for LLM function calling
    tool_registry = ToolRegistry.from_env()
    print(f"✓ ToolRegistry: {len(tool_registry.get_enabled_tools())} tools enabled")
    if tool_registry.get_enabled_tools():
        print(f"  Tools: {', '.join(tool_registry.get_enabled_tools())}")

    # Load agents (OpenCode format) - eagerly loaded for sub-agent dispatch
    agent_registry = None
    try:
        from tools.agents import create_default_agents
        agent_registry = create_default_agents()
        agent_names = [a.name for a in agent_registry.get_all()]
        print(f"✓ AgentRegistry: {len(agent_names)} agents loaded")
        if agent_names:
            print(f"  Agents: {', '.join(agent_names)}")
    except Exception as e:
        print(f"  ✗ Agents disabled — failed to load: {e}")
        agent_registry = None

    # Load skills (SKILL.md format) - lazy load only when needed
    # SKILLS_ENABLED=false skips loading entirely to save memory/time
    # MAX_SKILLS_LOADED limits MCP tool list size to avoid huge prompts
    # SKILLS_ALLOWLIST filters to only useful skills (comma-separated patterns)
    skill_registry = None
    if settings.SKILLS_ENABLED:
        try:
            from tools.skills import load_all_skills
            allowlist = [p.strip() for p in settings.SKILLS_ALLOWLIST.split(",") if p.strip()]
            skill_registry = load_all_skills(
                max_skills=settings.MAX_SKILLS_LOADED,
                allowlist=allowlist if allowlist else None
            )
            print(f"✓ SkillRegistry: {len(skill_registry.get_all())} skills loaded (max: {settings.MAX_SKILLS_LOADED}, allowlist: {len(allowlist)} patterns)")
        except Exception as e:
            print(f"  ✗ Skills disabled — failed to load: {e}")
            skill_registry = None

    # ── OcrProcessor ──────────────────────────────────────────────────────────
    ocr_processor: Optional[OcrProcessor] = None
    if settings.OCR_ENABLED:
        try:
            # Validate that paddleocr is importable before we proceed.
            # This gives an immediate, readable error instead of a silent
            # background-task failure.
            import importlib

            if importlib.util.find_spec("paddleocr") is None:
                raise ImportError("paddleocr package not found")
            if importlib.util.find_spec("paddle") is None:
                raise ImportError("paddlepaddle package not found")

            ocr_processor = OcrProcessor(
                lang=settings.OCR_LANG,
                confidence_threshold=settings.OCR_CONFIDENCE_THRESHOLD,
            )
            if settings.OCR_WARMUP:
                # Pre-load the PaddleOCR model in the background so the first
                # OCR request has no cold-start latency.  The done-callback
                # surfaces any load error as an ERROR log instead of silently
                # dropping it.
                warmup_task = asyncio.create_task(ocr_processor.warm_up())
                warmup_task.add_done_callback(_ocr_warmup_done)
                print(
                    f"✓ OCR enabled (lang={settings.OCR_LANG}, "
                    f"threshold={settings.OCR_CONFIDENCE_THRESHOLD}) "
                    f"— warm-up running in background"
                )
            else:
                print(
                    f"✓ OCR enabled (lang={settings.OCR_LANG}, "
                    f"threshold={settings.OCR_CONFIDENCE_THRESHOLD}) "
                    f"— warm-up skipped (OCR_WARMUP=false)"
                )
        except ImportError as exc:
            print(
                f"  ✗ OCR disabled — PaddleOCR/PaddlePaddle not installed: {exc}\n"
                f"    To enable OCR, install dependencies (see requirements.txt comments):\n"
                f'      pip install "numpy<2.0"\n'
                f"      pip install paddlepaddle==2.6.2 "
                f"-i https://www.paddlepaddle.org.cn/packages/stable/cpu/\n"
                f'      pip install "paddleocr==2.7.3"'
            )
            ocr_processor = None
    else:
        print("  OCR disabled (OCR_ENABLED=false)")

    app.state.memory = memory_manager
    app.state.llm_pool = llm_pool
    app.state.settings = settings
    app.state.capability_registry = capability_registry
    app.state.ocr = ocr_processor
    app.state.tool_registry = tool_registry
    app.state.agent_registry = agent_registry
    app.state.skill_registry = skill_registry
    app.state.agent_routing_memory = agent_routing_memory

    # ── Configure executors (wire module-level registries for dispatch) ────────
    from tools.executors import configure_agent_execution, configure_skill_execution

    if skill_registry is not None:
        configure_skill_execution(skill_registry)
    if agent_registry is not None:
        configure_agent_execution(agent_registry, llm_pool, tool_registry, agent_routing_memory)

    # ── DAG EvalGraph — Multi-Model Evaluation System ────────────────────────
    # Replaces the old monolithic AutoEvaluator with a DAG-based multi-model
    # evaluation graph.  Uses the local Qwen model (llm_pool[0]) as the
    # evaluation judge — separate from the chat model (MiniMax) to avoid
    # self-judging bias.
    #
    # Architecture:
    #   Layer 1 (parallel): ToolCorrectness, HallucinationDetection, MemoryCoherence
    #   Layer 2 (depends on L1): ResponseQuality (G-Eval), ToolUsageAppropriateness
    #   Layer 3: Weighted aggregation → Qdrant storage
    #
    # The GraphEvaluator provides the same interface as AutoEvaluator:
    #   - evaluate_recent()    → batch eval from Redis
    #   - get_trends(days)     → score trends from Qdrant
    #   - start_scheduler()    → periodic background evaluation
    #   - stats()              → collection info
    # Plus a new real-time hook: evaluate_exchange_rich(EvalExchange)
    auto_evaluator = None
    try:
        from models.eval_graph import GraphEvaluator

        embeddings = memory_manager._get_embeddings()
        vector_dim = memory_manager._vector_dim(embeddings)

        async def _eval_embed_text(text: str):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, embeddings.embed_query, text)

        auto_evaluator = GraphEvaluator(
            qdrant_async=memory_manager._qdrant_async,
            embed_fn=_eval_embed_text,
            llm_pool=llm_pool,
            redis_client=memory_manager.redis_client,
            vector_dim=vector_dim,
        )
        await auto_evaluator.initialize()
        await auto_evaluator.start_scheduler(
            interval_seconds=3600 * 4,  # every 4 hours
            initial_delay=300,          # 5 min after startup
        )
        print(
            f"✓ EvalGraph (DAG v1) initialized — "
            f"eval model: {auto_evaluator._graph.eval_model_name}, "
            f"nodes: {[n.name for n in auto_evaluator._graph._nodes]}, "
            f"scheduler: every 4h, delay: 5min"
        )
    except Exception as e:
        # Fallback to old AutoEvaluator if DAG fails to load
        try:
            from models.auto_eval import AutoEvaluator

            auto_evaluator = AutoEvaluator(
                qdrant_async=memory_manager._qdrant_async,
                embed_fn=_eval_embed_text,
                llm_pool=llm_pool,
                redis_client=memory_manager.redis_client,
                vector_dim=vector_dim,
            )
            await auto_evaluator.initialize()
            await auto_evaluator.start_scheduler(
                interval_seconds=3600 * 4,
                initial_delay=300,
            )
            print(f"✓ AutoEvaluator (legacy) initialized — DAG failed: {e}")
        except Exception as e2:
            print(f"  ✗ Evaluator disabled — DAG: {e}, Legacy: {e2}")
            auto_evaluator = None

    app.state.auto_evaluator = auto_evaluator

    print(f"✓ {len(llm_pool)} model endpoint(s) registered")
    print(
        f"✓ Default model: [{settings.DEFAULT_MODEL}] → {endpoints[settings.DEFAULT_MODEL]}"
    )
    print(f"✓ Embedding model: {settings.MEMORY_EMBEDDING_MODEL}")
    print(f"✓ Capability registry: {capability_registry.summary()}")
    print(
        f"✓ PaddleOCR: {'loaded (warm-up in progress…)' if ocr_processor is not None else 'NOT available'}"
    )

    yield

    # Drain shared httpx connection pools for every LLM endpoint.
    for llm in llm_pool:
        await llm.close()

    # Close the shared httpx client used by tool executors.
    from tools.executors import close_http_client
    await close_http_client()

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

# allow_credentials=True is only valid when specific origins are listed.
# The combination allow_origins=["*"] + allow_credentials=True is rejected
# by every modern browser per the CORS specification (§3.2).
_cors_use_credentials: bool = settings.CORS_ORIGINS != ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=_cors_use_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Routes are fully qualified in chat.py (/v1/... and /api/v1/...)
# so no prefix is needed here.
app.include_router(chat_router, tags=["chat"])

# MCP server for OpenCode/agent integration
try:
    from routers.mcp import router as mcp_router
    app.include_router(mcp_router, tags=["mcp"])
except ImportError:
    pass

# Auto-evaluation endpoints (Phase 3c)
from routers.evaluation import router as eval_router
app.include_router(eval_router, tags=["evaluation"])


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
    # Configure logging to see token stats
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    uvicorn.run(
        "main:app",  # module is main.py, not the app/ package
        host="0.0.0.0",
        port=settings.API_PORT,
        reload=settings.API_DEBUG,
        log_level="info",
    )
