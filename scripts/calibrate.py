"""Find MIN_SIM: print top-1 cosine similarity for in-scope vs out-of-scope questions.

Usage: python -m scripts.calibrate path/to/Sound.pdf
"""

import sys
import numpy as np

from app import chunker, extract, llm


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.calibrate path/to/Sound.pdf")
        sys.exit(1)

    pages = extract.extract_pages(sys.argv[1])
    chunks = chunker.chunk_pages(pages)
    vecs = np.vstack(
        [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    )

    in_scope = [
        "How is sound produced?",
        "What is frequency?",
        "Why can't sound travel in vacuum?",
        "What is an echo?",
        "What are ultrasound uses?",
    ]
    out_scope = [
        "Who won the cricket world cup?",
        "How do I bake a cake?",
        "What is the capital of France?",
        "Explain photosynthesis",
        "Write a python loop",
    ]

    def top(q: str) -> float:
        return float((vecs @ llm.embed(["search_query: " + q])[0]).max())

    in_scores = [top(q) for q in in_scope]
    out_scores = [top(q) for q in out_scope]

    print("in-scope :", [round(x, 2) for x in in_scores])
    print("out-scope:", [round(x, 2) for x in out_scores])
    print(
        "suggested MIN_SIM ~",
        round((min(in_scores) + max(out_scores)) / 2, 2),
        "(if min(in) <= max(out) your retrieval/chunking needs work)",
    )


if __name__ == "__main__":
    main()
