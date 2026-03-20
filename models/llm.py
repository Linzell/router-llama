from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, AsyncIterator, Optional, Union

import httpx

logger = logging.getLogger(__name__)

# How long to wait between wake-up probes while llama-server is loading
_WAKE_POLL_INTERVAL_S = 5
# Maximum time to wait for the model to finish loading (10 min — 9B at 65K ctx)
_WAKE_TIMEOUT_S = 600


class LLMRouter:
    """
    One instance per MODEL_ENDPOINT_N, stored in app.state.llm_pool.

    llama.cpp speaks POST /v1/chat/completions (OpenAI format).

    Streaming
    ---------
    OpenCode (and the AI SDK) sends ``stream: true`` by default.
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
    """

    def __init__(self, endpoint: str, index: int = 0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.index = index

    # ── Wake-up probe ─────────────────────────────────────────────────────────

    async def _wait_until_ready(self, client: httpx.AsyncClient) -> None:
        """
        Poll GET /health until the server returns HTTP 200.
        Logs progress so the operator can see what's happening in docker logs.
        """
        deadline = asyncio.get_event_loop().time() + _WAKE_TIMEOUT_S
        attempt = 0
        while asyncio.get_event_loop().time() < deadline:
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
            "model": "default",  # llama-server ignores this but needs a value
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
        Handles the idle-shutdown wake-up cycle (try → wait → retry once).
        """
        async with httpx.AsyncClient(timeout=300.0) as client:
            for attempt in (1, 2):
                try:
                    response = await client.post(
                        f"{self.endpoint}/v1/chat/completions",
                        json=payload,
                    )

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

                    return response.json()

                except (
                    httpx.ConnectError,
                    httpx.ReadError,
                    httpx.RemoteProtocolError,
                ) as exc:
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

        Uses httpx streaming so we never buffer the full response in memory.
        The caller wraps this iterator in a FastAPI StreamingResponse.

        Wake-up handling: if the initial connection fails or returns 503,
        we wait for the server to be ready and retry once.
        """
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
        )

        async def _attempt() -> httpx.Response:
            return await client.send(
                client.build_request(
                    "POST",
                    f"{self.endpoint}/v1/chat/completions",
                    json=payload,
                ),
                stream=True,
            )

        try:
            for attempt in (1, 2):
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

                    # Success — return an async generator that streams chunks
                    # and closes the client when done.
                    async def _iter_and_cleanup() -> AsyncIterator[bytes]:
                        try:
                            async for chunk in response.aiter_bytes():
                                yield chunk
                        finally:
                            await response.aclose()
                            await client.aclose()

                    return _iter_and_cleanup()

                except (
                    httpx.ConnectError,
                    httpx.ReadError,
                    httpx.RemoteProtocolError,
                ) as exc:
                    if attempt == 1:
                        logger.info(
                            "llama-server [%s] connection error (stream, %s) — waiting for server to start…",
                            self.endpoint,
                            exc,
                        )
                        await self._wait_until_ready(client)
                        continue
                    await client.aclose()
                    raise

        except Exception:
            await client.aclose()
            raise

        await client.aclose()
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
                pool.append(cls(endpoint=url, index=i - 1))
        return pool
