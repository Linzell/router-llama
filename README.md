# 🦙 Router Llama

FastAPI gateway in front of one or more `llama.cpp` servers, adding persistent memory and image support.

## Features

- **Two-tier memory** — Redis (short-term) + Qdrant (long-term semantic search with reranking)
- **Multi-model routing** — pool of LLM endpoints, selectable per request
- **OpenAI-compatible** — drop-in for `/v1/chat/completions`, works with OpenCode, openai-python, curl
- **Image / OCR** — PaddleOCR text extraction fallback when no vision model is configured

## Quick Start

```bash
cp .env.example .env
# Set at least: MODEL_ENDPOINT_1=http://host.docker.internal:8001

docker compose build api
docker compose up -d

curl http://localhost:8000/health
```

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `MODEL_ENDPOINT_1..9` | *(required)* | llama-server URLs |
| `DEFAULT_MODEL` | `0` | 0-based index of the default endpoint |
| `VISION_MODEL_ENDPOINT` | — | Vision-capable endpoint (Qwen-VL, LLaVA…) |
| `OCR_ENABLED` | `true` | Set `false` to disable OCR |
| `OCR_LANG` | `latin` | PaddleOCR language code |
| `CORS_ORIGINS` | `*` | Allowed origins (use specific URLs for credentialed requests) |
| `MAX_CONVERSATION_HISTORY` | `7` | Redis turns kept per session |
| `MEMORY_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (supports `session_id`, `model_index`) |
| `GET` | `/v1/models` | Model list |
| `POST` | `/api/v1/chat` | Plain-string message shortcut |
| `GET` | `/api/v1/sessions/{id}` | Fetch session history |
| `POST` | `/api/v1/sessions/{id}/clear` | Clear session history |
| `GET` | `/health` | Full health status |

## Running Tests

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

## PaddleOCR (local dev only)

```bash
pip install "numpy<2.0"
pip install paddlepaddle==2.6.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
pip install "paddleocr==2.7.3"
pip install -r requirements.txt
```
