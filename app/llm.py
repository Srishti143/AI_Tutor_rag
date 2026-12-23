"""Thin wrappers over Ollama for embeddings and chat.

Supports FAKE_MODELS=1 for deterministic offline plumbing tests.
"""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

DIM = 256


class ModelUnavailableError(RuntimeError):
    """Raised when the local Ollama service cannot be reached or times out."""


def _fake_embed(text: str) -> np.ndarray:
    """Deterministic bag-of-words hash embedding for offline tests."""
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalized float32 matrix (n, d).

    Normalized vectors ensure dot product == cosine similarity.
    Note: nomic-embed-text expects 'search_document: ' or 'search_query: ' prefixes.
    """
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        try:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": texts},
                timeout=120,
            )
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise ModelUnavailableError(
                f"Embedding service unavailable ({C.OLLAMA_URL}): {exc}"
            ) from exc
        m = np.array(r.json()["embeddings"], dtype="float32")

    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def chat(system: str, user: str) -> str:
    """Send system + user messages to the local LLM and return its reply text."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise ModelUnavailableError(
            f"Chat model unavailable ({C.OLLAMA_URL}): {exc}"
        ) from exc

    return r.json()["message"]["content"].strip()
