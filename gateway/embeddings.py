"""Local embeddings model with in-process LRU cache."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

EMBED_MODEL_ID: str = os.getenv(
    "EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
)

# Lazy-loaded singleton
_model = None


def get_model():
    """Return (and load on first call) the SentenceTransformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        _model = SentenceTransformer(EMBED_MODEL_ID)
    return _model


@lru_cache(maxsize=512)
def _encode_cached(text: str) -> tuple[float, ...]:
    """Encode a single text, caching by exact string content.

    Returns a tuple (hashable) so it can be cached by lru_cache.
    """
    model = get_model()
    vec = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
    return tuple(float(v) for v in vec)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings, using the LRU cache for repeated inputs."""
    return [list(_encode_cached(t)) for t in texts]


def build_embeddings_response(
    texts: list[str],
    vectors: list[list[float]],
    model_id: str,
) -> dict[str, Any]:
    """Build an OpenAI-compatible embeddings response payload."""
    data = [
        {"object": "embedding", "index": i, "embedding": emb}
        for i, emb in enumerate(vectors)
    ]
    # Rough token estimate (word count); real tokenisation not required here.
    total_tokens = sum(len(t.split()) for t in texts)
    return {
        "object": "list",
        "data": data,
        "model": model_id,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
    }
