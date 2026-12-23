"""Image metadata loading, embedding index, and relevance selection."""

import json
import os
import warnings
import numpy as np

from . import config as C, llm


def load_images(path: str = "data/images.json") -> list[dict]:
    """Load diagram metadata and warn if any PNG files are not yet in static/images/."""
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        img_path = os.path.join("static", "images", it["filename"])
        if not os.path.exists(img_path):
            warnings.warn(f"Diagram file not found yet: {img_path}", stacklevel=2)
    return items


def image_text(it: dict) -> str:
    """Format metadata for asymmetric document embedding."""
    return (
        f"search_document: {it['title']}. "
        f"{', '.join(it['keywords'])}. {it['description']}"
    )


def build_image_index(items: list[dict]) -> np.ndarray:
    """Embed all diagram descriptions once."""
    return llm.embed([image_text(i) for i in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
    grounded: bool = True,
) -> dict | None:
    """Select at most ONE best diagram, or None if ungrounded or below IMG_MIN_SIM."""
    if not grounded or not items:
        return None

    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    scores = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        scores[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])

    best_idx = int(np.argmax(scores))
    if scores[best_idx] < C.IMG_MIN_SIM:
        return None

    chosen = items[best_idx]
    return {
        **chosen,
        "url": f"/static/images/{chosen['filename']}",
        "score": round(float(scores[best_idx]), 3),
    }
