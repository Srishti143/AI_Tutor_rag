"""Sentence-aware chunking with overlap, preserving page and section metadata."""

import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(
    pages: list[dict], target_words: int = 140, overlap_words: int = 30
) -> list[dict]:
    """Split extracted pages into overlapping sentence-bounded chunks."""
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush():
        nonlocal buf, buf_pages
        if not buf:
            return
        text = " ".join(buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )
        # Carry tail sentences forward for overlap so boundary concepts aren't lost.
        tail: list[str] = []
        n = 0
        for s in reversed(buf):
            n += _words(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        buf, buf_pages = tail, set()

    for p in pages:
        lines = p["text"].split("\n")
        para: list[str] = []
        units: list[str | tuple[str, str]] = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush()
                buf, buf_pages = [], set()
                section = u[1]
                continue

            for sent in SENT.split(u):
                sent = sent.strip()
                if not sent:
                    continue
                if _words(sent) > target_words:
                    words = sent.split()
                    parts = [
                        " ".join(words[i : i + target_words])
                        for i in range(0, len(words), target_words)
                    ]
                else:
                    parts = [sent]

                for part in parts:
                    buf.append(part)
                    buf_pages.add(p["page"])
                    if _words(" ".join(buf)) >= target_words:
                        flush()

    flush()
    return chunks
