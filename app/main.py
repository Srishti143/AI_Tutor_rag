"""FastAPI backend for the RAG-Based AI Tutor with Automatic Image Retrieval."""

import os
import tempfile
import uuid

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # Built lazily on first /chat so server starts even if Ollama is slow.


@app.get("/")
def home():
    """Serve the single-page upload and chat UI."""
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """Extract PDF text, chunk it, embed chunks, and persist under a new topicId."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        path = tmp.name

    try:
        pages = extract.extract_pages(path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if os.path.exists(path):
            os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    try:
        vecs = [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    except llm.ModelUnavailableError as exc:
        raise HTTPException(503, f"Model service unavailable: {exc}") from exc

    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, np.vstack(vecs))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn):
    """Retrieve relevant chunks, generate a grounded answer, and pick at most one image."""
    global IMG_VECS
    q = body.question.strip()
    if len(q) < 2:
        raise HTTPException(422, "Question cannot be empty or whitespace")

    try:
        loaded = store.load(body.topicId)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId") from exc

    if loaded is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = loaded

    try:
        res = rag.answer(q, chunks, vecs)
        if IMG_VECS is None:
            IMG_VECS = images.build_image_index(IMAGES)
        img = images.pick_image(
            q, res["answer"], IMAGES, IMG_VECS, grounded=res["grounded"]
        )
    except llm.ModelUnavailableError as exc:
        raise HTTPException(503, f"Model service unavailable: {exc}") from exc

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    """Return diagram metadata and URLs for a valid topicId."""
    try:
        loaded = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId") from exc

    if loaded is None:
        raise HTTPException(404, "Unknown topicId")

    return [{**it, "url": f"/static/images/{it['filename']}"} for it in IMAGES]
