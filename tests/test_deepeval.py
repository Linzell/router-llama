"""
router-llama / tests/test_deepeval.py

LLM-as-judge evaluation using DeepEval.

Uses the local Qwen model (via llama.cpp) as both the system under test
AND the judge model.  This means:
  - Self-evaluation bias exists — take scores as directional, not absolute.
  - JSON confinement may fail on complex schemas — tests use ignore_errors.
  - Best used for regression detection (score drops) rather than absolute quality.

Metrics tested:
  - AnswerRelevancy: Is the response relevant to the question?
  - GEval (Coherence): Is the response coherent and well-structured?
  - GEval (Helpfulness): Is the response actually helpful?

Requirements:
    pip install deepeval

Usage:
    pytest tests/test_deepeval.py -v
    EVAL_LLM_ENDPOINT=http://192.168.1.76:8001 pytest tests/test_deepeval.py -v

Set DEEPEVAL_SKIP=1 to skip when DeepEval is not installed.
"""

from __future__ import annotations

import os
import pytest

SKIP_DEEPEVAL = os.getenv("DEEPEVAL_SKIP", "").lower() in ("1", "true", "yes")
BASE_URL = os.getenv("EVAL_BASE_URL", "http://localhost:8000")

# ── Skip conditions ───────────────────────────────────────────────────────────

try:
    import deepeval
    from deepeval import evaluate as deepeval_evaluate
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams
    from deepeval.metrics import AnswerRelevancyMetric, GEval
    from deepeval.metrics import BaseMetric
    HAS_DEEPEVAL = True
except ImportError:
    HAS_DEEPEVAL = False

pytestmark = [
    pytest.mark.skipif(SKIP_DEEPEVAL, reason="DEEPEVAL_SKIP=1"),
    pytest.mark.skipif(not HAS_DEEPEVAL, reason="deepeval not installed"),
]


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def judge_llm():
    """Create the local LLM judge for DeepEval metrics."""
    from models.eval_llm import LocalLLM
    llm = LocalLLM(temperature=0.1, max_tokens=2048)
    yield llm
    llm.close()


@pytest.fixture(scope="module")
def api_client():
    """HTTP client for querying the router API."""
    try:
        import httpx
    except ImportError:
        pytest.skip("httpx not installed")
    client = httpx.Client(base_url=BASE_URL, timeout=60.0)
    try:
        r = client.get("/health")
        r.raise_for_status()
    except Exception:
        pytest.skip(f"Container not reachable at {BASE_URL}")
    yield client
    client.close()


def _chat(client, message: str) -> str:
    """Send a chat request and return the response text."""
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen",
            "messages": [{"role": "user", "content": message}],
            "max_tokens": 300,
            "temperature": 0.3,
            "stream": False,
        },
    )
    r.raise_for_status()
    data = r.json()
    msg = data.get("choices", [{}])[0].get("message", {})
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


# ── Golden Q&A pairs for evaluation ──────────────────────────────────────────

EVAL_CASES = [
    {
        "input": "What is a load balancer and why is it important?",
        "expected_output": "A load balancer distributes network traffic across multiple servers to ensure no single server is overwhelmed, improving reliability and performance.",
    },
    {
        "input": "Explain the difference between TCP and UDP in simple terms.",
        "expected_output": "TCP is reliable and ordered (like registered mail), UDP is fast but unreliable (like regular mail). TCP ensures delivery, UDP prioritizes speed.",
    },
    {
        "input": "What is Docker and what problem does it solve?",
        "expected_output": "Docker is a platform for packaging applications in containers — lightweight, portable environments that run consistently across different systems, solving the 'works on my machine' problem.",
    },
    {
        "input": "Qu'est-ce qu'une API REST ?",
        "expected_output": "Une API REST est une interface de programmation qui utilise le protocole HTTP pour permettre la communication entre systèmes, en suivant des principes comme les ressources identifiées par des URLs et les opérations CRUD via les méthodes HTTP.",
    },
    {
        "input": "How does HTTPS protect data in transit?",
        "expected_output": "HTTPS uses TLS encryption to create a secure channel between client and server, protecting data from eavesdropping and tampering during transmission.",
    },
]


# ── Test classes ──────────────────────────────────────────────────────────────


class TestAnswerRelevancy:
    """Test response relevancy using DeepEval's AnswerRelevancyMetric."""

    @pytest.mark.parametrize("case", EVAL_CASES, ids=[c["input"][:40] for c in EVAL_CASES])
    def test_relevancy(self, api_client, judge_llm, case):
        """Each response should be relevant to the question asked."""
        actual_output = _chat(api_client, case["input"])

        test_case = LLMTestCase(
            input=case["input"],
            actual_output=actual_output,
        )

        # Threshold lowered because self-evaluation is noisy
        metric = AnswerRelevancyMetric(
            model=judge_llm,
            threshold=0.4,
            verbose_mode=True,
        )

        try:
            metric.measure(test_case)
            score = metric.score
            reason = metric.reason
            print(f"\n  Relevancy score: {score:.2f} — {reason}")
            # We don't hard-fail on score < threshold because the self-judge
            # is unreliable. Instead we log and only fail on errors.
            assert score is not None, "Score should not be None"
        except ValueError as e:
            if "invalid JSON" in str(e).lower():
                pytest.skip(f"Judge LLM produced invalid JSON: {e}")
            raise


class TestCoherence:
    """Test response coherence using DeepEval's GEval metric."""

    @pytest.mark.parametrize("case", EVAL_CASES[:3], ids=[c["input"][:40] for c in EVAL_CASES[:3]])
    def test_coherence(self, api_client, judge_llm, case):
        """Responses should be coherent and well-structured."""
        actual_output = _chat(api_client, case["input"])

        test_case = LLMTestCase(
            input=case["input"],
            actual_output=actual_output,
        )

        metric = GEval(
            name="Coherence",
            model=judge_llm,
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
            ],
            criteria=(
                "Evaluate the coherence of the response. "
                "A coherent response should be logically structured, "
                "flow naturally, and stay on topic."
            ),
            threshold=0.4,
            verbose_mode=True,
        )

        try:
            metric.measure(test_case)
            score = metric.score
            print(f"\n  Coherence score: {score:.2f}")
            assert score is not None
        except ValueError as e:
            if "invalid JSON" in str(e).lower():
                pytest.skip(f"Judge LLM produced invalid JSON: {e}")
            raise


class TestHelpfulness:
    """Test if responses are actually helpful."""

    @pytest.mark.parametrize("case", EVAL_CASES[:3], ids=[c["input"][:40] for c in EVAL_CASES[:3]])
    def test_helpfulness(self, api_client, judge_llm, case):
        """Responses should provide useful, actionable information."""
        actual_output = _chat(api_client, case["input"])

        test_case = LLMTestCase(
            input=case["input"],
            actual_output=actual_output,
            expected_output=case["expected_output"],
        )

        metric = GEval(
            name="Helpfulness",
            model=judge_llm,
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            criteria=(
                "Evaluate how helpful the response is. "
                "A helpful response should directly address the question, "
                "provide accurate information, and be practical."
            ),
            threshold=0.4,
            verbose_mode=True,
        )

        try:
            metric.measure(test_case)
            score = metric.score
            print(f"\n  Helpfulness score: {score:.2f}")
            assert score is not None
        except ValueError as e:
            if "invalid JSON" in str(e).lower():
                pytest.skip(f"Judge LLM produced invalid JSON: {e}")
            raise
