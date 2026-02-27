"""LLM proxy: canonicalization, system-prompt injection, timing.

Supports any OpenAI-compatible backend (Ollama, vLLM, LiteLLM, …).
Configure via LLM_BASE_URL (or the legacy VLLM_BASE_URL alias).
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, AsyncIterator

import httpx

# Accept both names so existing .env files using VLLM_BASE_URL still work.
LLM_BASE_URL: str = (
    os.getenv("LLM_BASE_URL")
    or os.getenv("VLLM_BASE_URL")
    or "http://ollama:11434"
)
SYSTEM_PROMPT: str = os.getenv("SYSTEM_PROMPT", "")
CANONICALIZE: bool = os.getenv("CANONICALIZE", "true").lower() in {"1", "true", "yes"}

# Shared async client — created once, reused for connection pooling.
_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=LLM_BASE_URL,
            timeout=httpx.Timeout(
                connect=10.0,
                read=300.0,  # allow long generation
                write=30.0,
                pool=5.0,
            ),
        )
    return _client


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _canonicalize_text(text: str) -> str:
    """Normalise whitespace to maximise shared-prefix cache hits."""
    text = text.strip()
    text = re.sub(r"\r\n|\r", "\n", text)   # unify line endings
    text = re.sub(r"[ \t]{2,}", " ", text)  # collapse horizontal whitespace
    return text


def _canonicalize_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not CANONICALIZE:
        return messages
    out: list[dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if isinstance(m.get("content"), str):
            m["content"] = _canonicalize_text(m["content"])
        out.append(m)
    return out


def _inject_system_prompt(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not SYSTEM_PROMPT:
        return messages
    if any(m.get("role") == "system" for m in messages):
        return messages  # caller already provided a system message
    return [{"role": "system", "content": SYSTEM_PROMPT}, *messages]


# ---------------------------------------------------------------------------
# Forwarding helpers
# ---------------------------------------------------------------------------

def _prepare_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply defaults + message transformations to the incoming payload."""
    payload = dict(payload)
    payload.setdefault("temperature", 0.0)
    payload.setdefault("max_tokens", 512)

    messages: list[dict[str, Any]] = payload.get("messages", [])
    messages = _inject_system_prompt(messages)
    messages = _canonicalize_messages(messages)
    payload["messages"] = messages
    return payload


async def forward_chat(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], int, float]:
    """Forward a non-streaming chat-completion request to vLLM.

    Returns:
        (response_body, http_status_code, upstream_latency_ms)
    """
    payload = _prepare_payload(payload)
    client = _get_client()
    t0 = time.perf_counter()
    resp = await client.post("/v1/chat/completions", json=payload)
    latency_ms = (time.perf_counter() - t0) * 1_000.0
    try:
        body = resp.json()
    except Exception:
        body = {"error": resp.text}
    return body, resp.status_code, latency_ms


async def stream_chat(
    payload: dict[str, Any],
) -> tuple[AsyncIterator[bytes], float]:
    """Forward a streaming chat-completion request to vLLM.

    Yields raw SSE bytes from vLLM. Returns the start timestamp so callers
    can compute TTFT after the first chunk arrives.
    """
    payload = _prepare_payload(payload)
    client = _get_client()
    t0 = time.perf_counter()

    async def _iter(req_ctx) -> AsyncIterator[bytes]:  # type: ignore[no-untyped-def]
        async with req_ctx as resp:
            async for chunk in resp.aiter_bytes():
                yield chunk

    req_ctx = client.stream("POST", "/v1/chat/completions", json=payload)
    return _iter(req_ctx), t0
