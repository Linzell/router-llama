"""
router-llama / models/llm.py

LLM proxy — one LLMRouter instance per MODEL_ENDPOINT_N.

Performance optimisations (v2)
───────────────────────────────
• Shared AsyncClient   — a single httpx.AsyncClient is created lazily per
                         LLMRouter instance and reused across all requests.
                         This enables TCP connection keep-alive and the httpx
                         connection pool, eliminating the ~30-100 ms TCP+TLS
                         handshake that the previous per-request
                         `async with httpx.AsyncClient()` pattern paid on
                         every call.

• Connection limits    — httpx.Limits(max_keepalive_connections=5,
                         max_connections=10) caps resource usage while still
                         allowing bursts of concurrent requests to the same
                         upstream llama-server.

• Timing logs          — every completed HTTP round-trip logs its duration at
                         DEBUG level so slow upstream responses are visible in
                         docker logs without any external tracing tool.

• async close()        — call this from the FastAPI lifespan cleanup so the
                         shared client (and its connection pool) is properly
                         drained on shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, AsyncIterator, Optional, Union

import httpx

logger = logging.getLogger(__name__)

# How long to wait between wake-up probes while llama-server is loading
_WAKE_POLL_INTERVAL_S = 5
# Maximum time to wait for the model to finish loading (10 min — 9B at 65K ctx)
_WAKE_TIMEOUT_S = 600

# ── Shared-client configuration ───────────────────────────────────────────────

# Fine-grained timeout for the shared client.
# connect : time to establish the TCP connection.
# read    : time to wait for a response chunk (long for streaming completions).
# write   : time to send the request body.
# pool    : time to wait for a free slot in the connection pool.
_CLIENT_TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=300.0,
    write=30.0,
    pool=5.0,
)

# Connection pool caps.
# max_keepalive_connections : persistent keep-alive connections held open.
# max_connections           : hard cap on total simultaneous connections.
# keepalive_expiry          : idle connection TTL in seconds.
_CLIENT_LIMITS = httpx.Limits(
    max_keepalive_connections=5,
    max_connections=10,
    keepalive_expiry=30.0,
)


class LLMRouter:
    """
    One instance per MODEL_ENDPOINT_N, stored in app.state.llm_pool.

    llama.cpp speaks POST /v1/chat/completions (OpenAI format).

    OpenRouter support
    ------------------
    Set OPENROUTER_API_KEY env var and use an endpoint like:
      MODEL_ENDPOINT_1=https://openrouter.ai/api/v1
    The router will include the API key in requests and use the
    configured model name (via MODEL_NAME env var) instead of the default.

    Streaming
    ---------
    OpenCode (and the AI SDK) sends stream: true by default.
    llama-server responds with ``text/event-stream`` SSE chunks.
    If we try to call ``response.json()`` on an SSE body we get
    ``JSONDecodeError: Expecting value: line 1 column 1``.

    ``chat_completions()`` now returns:
      - ``dict``            when stream=False  (parsed JSON)
      - ``AsyncIterator[bytes]``  when stream=True   (raw SSE chunks)

    The FastAPI endpoint wraps the iterator in a ``StreamingResponse``
    with ``media_type="text/event-stream"`` so the client gets a
    faithful proxy of the upstream SSE.

    Wake-up handling
    ----------------
    When llama_server_idle_timeout_s fires, llama-server exits and systemd
    restarts it on the next request (Restart=always).  During the ~60-90s
    reload window the server may:
      - Refuse the TCP connection entirely  -> httpx.ConnectError
      - Accept the connection but return an empty body  -> JSONDecodeError
      - Return HTTP 503 with {"error": "loading model"}

    chat_completions() retries transparently until the server is ready.

    Shared client
    -------------
    A single httpx.AsyncClient is created lazily on the first request and
    reused for the lifetime of the LLMRouter instance.  Call ``await
    router.close()`` from the FastAPI lifespan cleanup to drain the pool.
    """

    def __init__(self, endpoint: str, index: int = 0, model_name: Optional[str] = None) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.index = index
        self.model_name = model_name
        self._api_key = os.getenv("OPENROUTER_API_KEY")
        # Shared client — populated lazily on first use.
        self._client: Optional[httpx.AsyncClient] = None

    # ── Shared client ─────────────────────────────────────────────────────────

    def _get_client(self) -> httpx.AsyncClient:
        """
        Return (or lazily create) the shared AsyncClient for this endpoint.

        The client is intentionally NOT recreated if it is closed — that only
        happens in close() during server shutdown, at which point no new
        requests should arrive.
        """
        if self._client is None or self._client.is_closed:
            headers = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
                headers["HTTP-Referer"] = "https://router-llama.local"
                headers["X-Title"] = "RouterLlama"
            self._client = httpx.AsyncClient(
                timeout=_CLIENT_TIMEOUT,
                limits=_CLIENT_LIMITS,
                headers=headers,
            )
            logger.debug(
                "LLMRouter[%d] created shared AsyncClient for %s",
                self.index,
                self.endpoint,
            )
        return self._client

    async def close(self) -> None:
        """
        Drain the shared connection pool and close the client.

        Call this from the FastAPI lifespan cleanup::

            for llm in app.state.llm_pool:
                await llm.close()
        """
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            logger.debug("LLMRouter[%d] shared AsyncClient closed.", self.index)

    # ── Wake-up probe ─────────────────────────────────────────────────────────

    async def _wait_until_ready(self, client: httpx.AsyncClient) -> None:
        """
        Poll GET /health until the server returns HTTP 200.
        Logs progress so the operator can see what's happening in docker logs.
        """
        deadline = asyncio.get_running_loop().time() + _WAKE_TIMEOUT_S
        attempt = 0
        while asyncio.get_running_loop().time() < deadline:
            attempt += 1
            try:
                r = await client.get(
                    f"{self.endpoint}/health",
                    timeout=10.0,
                )
                if r.status_code == 200:
                    if attempt > 1:
                        logger.info(
                            "llama-server [%s] ready after %d probe(s)",
                            self.endpoint,
                            attempt,
                        )
                    return
                # 503 = process alive but still loading weights
                logger.info(
                    "llama-server [%s] waking up (HTTP %d) — probe %d, retrying in %ds…",
                    self.endpoint,
                    r.status_code,
                    attempt,
                    _WAKE_POLL_INTERVAL_S,
                )
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                logger.info(
                    "llama-server [%s] not yet accepting connections — probe %d, retrying in %ds…",
                    self.endpoint,
                    attempt,
                    _WAKE_POLL_INTERVAL_S,
                )
            await asyncio.sleep(_WAKE_POLL_INTERVAL_S)

        raise TimeoutError(
            f"llama-server at {self.endpoint} did not become ready "
            f"within {_WAKE_TIMEOUT_S}s"
        )

    # ── Core call ─────────────────────────────────────────────────────────────

    async def chat_completions(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stream: bool = False,
        extra: Optional[dict[str, Any]] = None,
    ) -> Union[dict, AsyncIterator[bytes]]:
        """
        POST /v1/chat/completions.

        Returns:
          - dict                when stream=False (parsed JSON body)
          - AsyncIterator[bytes] when stream=True  (raw SSE byte chunks)

        The streaming iterator yields complete SSE lines (``data: {...}\\n\\n``)
        that can be forwarded directly to the client via StreamingResponse.
        """
        payload: dict[str, Any] = {
            "model": self.model_name or "default",  # OpenRouter requires actual model ID
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if extra:
            payload.update(extra)

        if stream:
            return await self._stream_completions(payload)
        else:
            return await self._json_completions(payload)

    # ── Non-streaming (JSON) path ─────────────────────────────────────────────

    async def _json_completions(self, payload: dict[str, Any]) -> dict:
        """
        Send a non-streaming request and return parsed JSON.

        Uses the shared AsyncClient so the underlying TCP connection is
        reused across requests (no per-call handshake).

        Handles the idle-shutdown wake-up cycle (try → wait → retry once).
        """
        client = self._get_client()
        if self.endpoint.rstrip("/").endswith("/api/v1"):
            url = f"{self.endpoint}/chat/completions"
        else:
            url = f"{self.endpoint}/v1/chat/completions"

        # Log payload and response at DEBUG level (not INFO) to avoid
        # flooding production logs with full request/response bodies.
        logger.debug("Sending to upstream: %s", payload)

        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                response = await client.post(url, json=payload)

                logger.debug("Upstream response status: %s", response.status_code)

                # 503 = model still loading
                if response.status_code == 503:
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] returned 503 — waiting for model to load…",
                            self.endpoint,
                        )
                        await self._wait_until_ready(client)
                        continue
                    response.raise_for_status()

                response.raise_for_status()

                # Empty body = server accepted TCP but exited mid-response
                if not response.content.strip():
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] returned empty body — waiting for reload…",
                            self.endpoint,
                        )
                        await self._wait_until_ready(client)
                        continue
                    raise ValueError(
                        f"llama-server at {self.endpoint} returned an empty response "
                        "after waiting for reload"
                    )

                elapsed_ms = (time.perf_counter() - t0) * 1000
                logger.debug(
                    "LLMRouter[%d] _json_completions: %.0fms (attempt=%d)",
                    self.index,
                    elapsed_ms,
                    attempt,
                )
                return response.json()

            except (
                httpx.ConnectError,
                httpx.ReadError,
                httpx.RemoteProtocolError,
                httpx.HTTPStatusError,
            ) as exc:
                # Log response body for 4xx errors to identify problematic fields
                if isinstance(exc, httpx.HTTPStatusError):
                    try:
                        error_body = exc.response.text[:2000]
                        logger.error(
                            "[DEBUG] HTTP %d error body: %s",
                            exc.response.status_code,
                            error_body,
                        )
                    except Exception:
                        pass
                if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] connection error (%s) — waiting for server to start…",
                            self.endpoint,
                            exc,
                        )
                        await self._wait_until_ready(client)
                        continue
                raise

        raise RuntimeError(f"_json_completions: exhausted retries for {self.endpoint}")

    # ── Streaming (SSE) path ──────────────────────────────────────────────────

    async def _stream_completions(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[bytes]:
        """
        Send a streaming request and yield raw SSE byte chunks.

        Uses the shared AsyncClient so the underlying TCP connection is
        reused (no per-stream handshake).

        Wake-up handling: if the initial connection fails or returns 503,
        we wait for the server to be ready and retry once.
        """
        client = self._get_client()
        if self.endpoint.rstrip("/").endswith("/api/v1"):
            url = f"{self.endpoint}/chat/completions"
        else:
            url = f"{self.endpoint}/v1/chat/completions"

        async def _attempt() -> httpx.Response:
            return await client.send(
                client.build_request("POST", url, json=payload),
                stream=True,
            )

        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                response = await _attempt()

                # 503 = still loading
                if response.status_code == 503:
                    await response.aclose()
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] returned 503 (stream) — waiting for model to load…",
                            self.endpoint,
                        )
                        await self._wait_until_ready(client)
                        continue
                    raise httpx.HTTPStatusError(
                        "503 after retry",
                        request=response.request,
                        response=response,
                    )

                response.raise_for_status()

                elapsed_ms = (time.perf_counter() - t0) * 1000
                logger.debug(
                    "LLMRouter[%d] stream TTFB: %.0fms (attempt=%d)",
                    self.index,
                    elapsed_ms,
                    attempt,
                )

                # Success — return an async generator that streams chunks.
                # The shared client is NOT closed here — it lives for the
                # lifetime of the LLMRouter.  Only the response is closed.
                async def _iter_and_close_response() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in response.aiter_bytes():
                            yield chunk
                    finally:
                        await response.aclose()

                return _iter_and_close_response()

            except (
                httpx.ConnectError,
                httpx.ReadError,
                httpx.RemoteProtocolError,
                httpx.HTTPStatusError,
            ) as exc:
                # Log response body for 4xx errors to identify problematic fields
                if isinstance(exc, httpx.HTTPStatusError):
                    try:
                        error_body = exc.response.text[:2000]
                        logger.error(
                            "[DEBUG] HTTP %d error body (stream): %s",
                            exc.response.status_code,
                            error_body,
                        )
                    except Exception:
                        pass
                if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] connection error (stream, %s) — waiting for server to start…",
                            self.endpoint,
                            exc,
                        )
                        await self._wait_until_ready(client)
                        continue
                raise

        raise RuntimeError(
            f"_stream_completions: exhausted retries for {self.endpoint}"
        )

    # ── Convenience wrapper ───────────────────────────────────────────────────

    async def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """Convenience wrapper — returns the assistant content string directly."""
        data = await self.chat_completions(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
        # data is always a dict when stream=False
        assert isinstance(data, dict)
        return data["choices"][0]["message"]["content"]

    # ── Class helpers ─────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> list["LLMRouter"]:
        """Build a pool from MODEL_ENDPOINT_1 … MODEL_ENDPOINT_9 env vars."""
        pool: list[LLMRouter] = []
        for i in range(1, 10):
            url = os.getenv(f"MODEL_ENDPOINT_{i}", "").strip()
            if url:
                model_name = os.getenv(f"MODEL_NAME_{i}", "").strip() or None
                pool.append(cls(endpoint=url, index=i - 1, model_name=model_name))
        return pool
