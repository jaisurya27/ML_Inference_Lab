"""Stateful Inference Gateway — FastAPI entry-point."""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from embeddings import (
    EMBED_MODEL_ID,
    build_embeddings_response,
    embed_texts,
    get_model,
)
from logging_utils import write_jsonl
from proxy import forward_chat, stream_chat

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LOGS_DIR = Path(os.getenv("LOGS_DIR", "/logs"))
LOG_FILE = LOGS_DIR / "requests.jsonl"

# Optional Prometheus metrics (graceful degradation if not installed)
try:
    from prometheus_client import (  # type: ignore[import]
        CONTENT_TYPE_LATEST,
        Counter,
        Histogram,
        generate_latest,
    )

    _req_count = Counter(
        "gateway_requests_total", "Total gateway requests", ["endpoint", "status"]
    )
    _gw_latency = Histogram(
        "gateway_total_ms", "Gateway round-trip latency (ms)", ["endpoint"]
    )
    _upstream_latency = Histogram(
        "vllm_upstream_ms", "vLLM upstream latency (ms)"
    )
    _METRICS = True
except ImportError:
    _METRICS = False

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Stateful Inference Gateway", version="0.1.0")


@app.on_event("startup")
async def _startup() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Eagerly load the embedding model so the first /v1/embeddings call is fast.
    get_model()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Metrics (optional)
# ---------------------------------------------------------------------------


@app.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    if not _METRICS:
        return Response(content="# prometheus_client not installed\n", media_type="text/plain")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Chat completions — proxy to vLLM
# ---------------------------------------------------------------------------


@app.post("/v1/chat/completions", tags=["inference"])
async def chat_completions(request: Request) -> Response:
    request_id = str(uuid.uuid4())
    t_start = time.perf_counter()

    try:
        payload: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "request body must be valid JSON"}, status_code=400)

    prompt_chars = sum(
        len(str(m.get("content", ""))) for m in payload.get("messages", [])
    )
    headers = {"X-Request-Id": request_id}
    is_stream = payload.get("stream", False)

    if is_stream:
        # ── streaming path ───────────────────────────────────────────────
        byte_iter, t0 = await stream_chat(payload)
        upstream_ms_ref: list[float] = []

        async def _streaming_body() -> Any:
            first = True
            async for chunk in byte_iter:
                if first:
                    upstream_ms_ref.append((time.perf_counter() - t0) * 1_000.0)
                    first = False
                yield chunk

        # Log *after* stream started (best-effort; upstream_ms = TTFT proxy)
        total_ms = (time.perf_counter() - t_start) * 1_000.0
        write_jsonl(
            LOG_FILE,
            {
                "request_id": request_id,
                "endpoint": "chat_completions",
                "stream": True,
                "prompt_chars": prompt_chars,
                "gateway_total_ms": round(total_ms, 2),
                "vllm_upstream_ms": None,  # TTFT not yet available
            },
        )
        return StreamingResponse(
            _streaming_body(),
            media_type="text/event-stream",
            headers=headers,
        )

    # ── non-streaming path ───────────────────────────────────────────────
    body, upstream_status, upstream_ms = await forward_chat(payload)
    total_ms = (time.perf_counter() - t_start) * 1_000.0

    log_rec = {
        "request_id": request_id,
        "endpoint": "chat_completions",
        "stream": False,
        "prompt_chars": prompt_chars,
        "upstream_status": upstream_status,
        "gateway_total_ms": round(total_ms, 2),
        "vllm_upstream_ms": round(upstream_ms, 2),
    }
    write_jsonl(LOG_FILE, log_rec)

    if _METRICS:
        _req_count.labels(endpoint="chat", status=str(upstream_status)).inc()
        _gw_latency.labels(endpoint="chat").observe(total_ms)
        _upstream_latency.observe(upstream_ms)

    return JSONResponse(content=body, status_code=upstream_status, headers=headers)


# ---------------------------------------------------------------------------
# Embeddings — local sentence-transformers model
# ---------------------------------------------------------------------------


@app.post("/v1/embeddings", tags=["inference"])
async def embeddings(request: Request) -> JSONResponse:
    request_id = str(uuid.uuid4())
    t_start = time.perf_counter()

    try:
        payload: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "request body must be valid JSON"}, status_code=400)

    raw_input = payload.get("input", [])
    if isinstance(raw_input, str):
        texts = [raw_input]
    elif isinstance(raw_input, list) and all(isinstance(t, str) for t in raw_input):
        texts = raw_input
    else:
        return JSONResponse(
            {"error": "input must be a string or list of strings"}, status_code=422
        )

    try:
        vectors = embed_texts(texts)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    model_id = payload.get("model", EMBED_MODEL_ID)
    response_body = build_embeddings_response(texts, vectors, model_id)
    total_ms = (time.perf_counter() - t_start) * 1_000.0

    write_jsonl(
        LOG_FILE,
        {
            "request_id": request_id,
            "endpoint": "embeddings",
            "num_texts": len(texts),
            "gateway_total_ms": round(total_ms, 2),
        },
    )

    if _METRICS:
        _req_count.labels(endpoint="embeddings", status="200").inc()
        _gw_latency.labels(endpoint="embeddings").observe(total_ms)

    return JSONResponse(
        content=response_body, headers={"X-Request-Id": request_id}
    )
