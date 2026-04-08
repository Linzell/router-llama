"""
router-llama / models/eval_llm.py

Custom DeepEval LLM class that uses the local llama.cpp backend.

This allows DeepEval's LLM-as-judge metrics (answer relevancy, faithfulness,
hallucination, task completion) to use our self-hosted Qwen model instead of
requiring an OpenAI API key.

Usage:
    from models.eval_llm import LocalLLM
    from deepeval.metrics import AnswerRelevancyMetric

    judge = LocalLLM()
    metric = AnswerRelevancyMetric(model=judge, threshold=0.5)
    metric.measure(test_case)

Caveats:
    - Self-evaluation (model judging its own outputs) has known biases.
    - Smaller models (9B) produce less reliable judgments than 70B+ models.
    - JSON confinement is handled via prompt engineering + retry (no grammar
      enforcement available through the HTTP API).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

# The LLM backend endpoint — same as the one used for chat.
# In Docker: http://192.168.1.76:8001
# Override via EVAL_LLM_ENDPOINT env var.
_DEFAULT_ENDPOINT = os.getenv(
    "EVAL_LLM_ENDPOINT",
    os.getenv("MODEL_ENDPOINT_1", "http://192.168.1.76:8001"),
)

# Max retries for JSON extraction from LLM output
_MAX_JSON_RETRIES = 3


def _extract_json(text: str) -> Optional[dict]:
    """Try to extract a JSON object from LLM output, handling common issues."""
    text = text.strip()

    def _is_schema_echo(obj: dict) -> bool:
        """Detect when the LLM echoes the JSON schema instead of data."""
        return "$defs" in obj or "$schema" in obj or "properties" in obj

    # Try direct parse first
    try:
        result = json.loads(text)
        if isinstance(result, dict) and not _is_schema_echo(result):
            return result
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code blocks
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group(1).strip())
            if isinstance(result, dict) and not _is_schema_echo(result):
                return result
        except json.JSONDecodeError:
            pass

    # Try finding each top-level { ... } block (skip schema echoes)
    brace_start = text.find("{")
    while brace_start >= 0:
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        result = json.loads(text[brace_start : i + 1])
                        if isinstance(result, dict) and not _is_schema_echo(result):
                            return result
                    except json.JSONDecodeError:
                        pass
                    # Move past this block and look for the next one
                    brace_start = text.find("{", i + 1)
                    break
        else:
            # Unmatched braces — give up
            break

    return None


try:
    from deepeval.models import DeepEvalBaseLLM as _Base
except ImportError:
    # If deepeval isn't installed, use object as base.
    # The class still works for non-DeepEval usage (auto_eval.py).
    _Base = object  # type: ignore[misc,assignment]


class LocalLLM(_Base):
    """
    DeepEval-compatible LLM wrapper for the local llama.cpp backend.

    Implements the DeepEvalBaseLLM interface:
      - get_model_name() -> str
      - load_model() -> Any
      - generate(prompt: str) -> str
      - a_generate(prompt: str) -> str
      - generate(prompt: str, schema: BaseModel) -> BaseModel  (JSON confined)
      - a_generate(prompt: str, schema: BaseModel) -> BaseModel
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model_name: str = "local-qwen",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        self.endpoint = (endpoint or _DEFAULT_ENDPOINT).rstrip("/")
        self._model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def get_model_name(self) -> str:
        return self._model_name

    def load_model(self) -> Any:
        return self

    def _get_client(self):
        if self._client is None:
            import httpx
            self._client = httpx.Client(timeout=120.0)
        return self._client

    def _get_async_client(self):
        import httpx
        return httpx.AsyncClient(timeout=120.0)

    def _call_llm(self, prompt: str, *, temperature: Optional[float] = None) -> str:
        """Synchronous LLM call via HTTP."""
        client = self._get_client()
        url = f"{self.endpoint}/v1/chat/completions"
        payload = {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": temperature or self.temperature,
            # Disable Qwen3 thinking mode — the reasoning chain consumes all
            # tokens, leaving content empty which breaks JSON extraction.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("choices", [{}])[0].get("message", {})
        return (msg.get("content") or msg.get("reasoning_content") or "").strip()

    async def _acall_llm(self, prompt: str, *, temperature: Optional[float] = None) -> str:
        """Async LLM call via HTTP."""
        async with self._get_async_client() as client:
            url = f"{self.endpoint}/v1/chat/completions"
            payload = {
                "model": "default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": temperature or self.temperature,
                # Disable Qwen3 thinking mode (see _call_llm comment).
                "chat_template_kwargs": {"enable_thinking": False},
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("choices", [{}])[0].get("message", {})
            return (msg.get("content") or msg.get("reasoning_content") or "").strip()

    # ── DeepEval interface (string mode) ──────────────────────────────────────

    def generate(self, prompt: str, schema=None):
        """
        Generate a response. If schema (Pydantic BaseModel) is provided,
        enforce JSON output matching that schema.
        """
        if schema is not None:
            return self._generate_json(prompt, schema)
        return self._call_llm(prompt)

    async def a_generate(self, prompt: str, schema=None):
        """Async version of generate."""
        if schema is not None:
            return await self._a_generate_json(prompt, schema)
        return await self._acall_llm(prompt)

    # ── JSON-confined generation ──────────────────────────────────────────────

    @staticmethod
    def _build_json_example(schema) -> str:
        """Build a concrete example from the Pydantic schema fields."""
        json_schema = schema.model_json_schema()
        # Build a simple example showing expected field names and types
        example = {}
        props = json_schema.get("properties", {})
        for key, meta in props.items():
            typ = meta.get("type", "string")
            if typ == "array":
                item_ref = meta.get("items", {}).get("$ref", "")
                # For arrays of objects, show a placeholder item
                if item_ref:
                    ref_name = item_ref.split("/")[-1]
                    defs = json_schema.get("$defs", {})
                    if ref_name in defs:
                        sub_props = defs[ref_name].get("properties", {})
                        item_example = {}
                        for sk, sm in sub_props.items():
                            st = sm.get("type", "string")
                            if "enum" in sm:
                                item_example[sk] = sm["enum"][0]
                            elif st == "string":
                                item_example[sk] = f"<{sk}>"
                            elif st == "number":
                                item_example[sk] = 0.0
                            else:
                                item_example[sk] = f"<{sk}>"
                        example[key] = [item_example]
                    else:
                        example[key] = ["..."]
                else:
                    example[key] = ["..."]
            elif typ == "string":
                if "enum" in meta:
                    example[key] = meta["enum"][0]
                else:
                    example[key] = f"<{key}>"
            elif typ == "number":
                example[key] = 0.0
            else:
                example[key] = f"<{key}>"
        return json.dumps(example, indent=2)

    def _generate_json(self, prompt: str, schema):
        """Generate output conforming to a Pydantic schema with retry."""
        example = self._build_json_example(schema)
        enhanced_prompt = (
            f"{prompt}\n\n"
            f"Respond ONLY with a JSON object like this example structure:\n"
            f"```json\n{example}\n```\n"
            f"Fill in the actual values. Do NOT echo the schema definition. "
            f"Respond with ONLY the JSON, no other text."
        )

        for attempt in range(_MAX_JSON_RETRIES + 1):
            raw = self._call_llm(enhanced_prompt, temperature=0.05)
            parsed = _extract_json(raw)
            if parsed is not None:
                try:
                    return schema(**parsed)
                except Exception as e:
                    logger.debug(
                        "JSON schema validation failed (attempt %d): %s",
                        attempt + 1, e,
                    )
            else:
                logger.debug(
                    "JSON extraction failed (attempt %d): %.200s",
                    attempt + 1, raw,
                )

        # Last resort: try to construct with whatever we have
        raise ValueError(
            f"Evaluation LLM failed to produce valid JSON after "
            f"{_MAX_JSON_RETRIES + 1} attempts. Last output: {raw[:200]}"
        )

    async def _a_generate_json(self, prompt: str, schema):
        """Async version of _generate_json."""
        example = self._build_json_example(schema)
        enhanced_prompt = (
            f"{prompt}\n\n"
            f"Respond ONLY with a JSON object like this example structure:\n"
            f"```json\n{example}\n```\n"
            f"Fill in the actual values. Do NOT echo the schema definition. "
            f"Respond with ONLY the JSON, no other text."
        )

        for attempt in range(_MAX_JSON_RETRIES + 1):
            raw = await self._acall_llm(enhanced_prompt, temperature=0.05)
            parsed = _extract_json(raw)
            if parsed is not None:
                try:
                    return schema(**parsed)
                except Exception as e:
                    logger.debug(
                        "JSON schema validation failed (attempt %d): %s",
                        attempt + 1, e,
                    )
            else:
                logger.debug(
                    "JSON extraction failed (attempt %d): %.200s",
                    attempt + 1, raw,
                )

        raise ValueError(
            f"Evaluation LLM failed to produce valid JSON after "
            f"{_MAX_JSON_RETRIES + 1} attempts. Last output: {raw[:200]}"
        )

    def close(self):
        if self._client:
            self._client.close()
            self._client = None
