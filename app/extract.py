"""PDF -> clean text pages.

Handles 2-column textbook layouts, overprinted bold text, and running headers/footers.
"""

import re
import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _dedupe_lines(text: str) -> str:
    """Collapse consecutive duplicate lines caused by overprinted bold text."""
    out: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return list of {'page': int, 'text': str}.

    Raises ValueError for corrupt, empty, or scanned (image-only) PDFs.
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Not a valid PDF: {exc}") from exc

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages: list[dict] = []
    for i, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]

        # Reading order: left column top->bottom, then right column top->bottom.
        def sort_key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        blocks.sort(key=sort_key)
        text = "\n".join(b[4] for b in blocks)
        text = _dedupe_lines(text)
        if text:
            pages.append({"page": i, "text": text})

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")

    return pages
