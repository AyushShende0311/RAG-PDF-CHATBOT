"""
main.py
-------
FastAPI application exposing the RAG pipeline via REST endpoints.
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.ingestion import index_pdf, retrieve_chunks
from app.generator import generate_answer

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Startup: auto-index default PDF if present ────────────────────────────────
DEFAULT_PDF = os.getenv("DEFAULT_PDF_PATH", "data/document.pdf")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Index the default PDF on startup (if it exists)."""
    if os.path.exists(DEFAULT_PDF):
        logger.info("Auto-indexing default PDF: %s", DEFAULT_PDF)
        try:
            count = index_pdf(DEFAULT_PDF)
            logger.info("Startup indexing complete: %d chunks", count)
        except Exception as e:
            logger.error("Startup indexing failed: %s", e)
    else:
        logger.warning("Default PDF not found at %s — skipping auto-index.", DEFAULT_PDF)
    yield


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG PDF Chatbot",
    description="Ask questions about any PDF using Retrieval-Augmented Generation.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Your question about the PDF")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class ChunkResult(BaseModel):
    text: str
    page: int
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[ChunkResult]


class IndexResponse(BaseModel):
    message: str
    chunks_indexed: int
    pdf_path: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    """Liveness probe — used by Docker and Cloud Run."""
    return {"status": "ok"}


@app.get("/", tags=["System"])
def root():
    return {
        "message": "RAG PDF Chatbot is running.",
        "docs": "/docs",
        "endpoints": ["/index", "/query", "/health"],
    }


@app.post("/index", response_model=IndexResponse, tags=["Indexing"])
def index_document(pdf_path: str = DEFAULT_PDF):
    """
    Index a PDF from the server's filesystem into ChromaDB.

    - Extracts text from every page
    - Splits into overlapping chunks
    - Embeds with a local SentenceTransformer model
    - Stores in ChromaDB for retrieval
    """
    try:
        count = index_pdf(pdf_path)
        return IndexResponse(
            message="PDF indexed successfully.",
            chunks_indexed=count,
            pdf_path=pdf_path,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("Indexing error: %s", e)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")


@app.post("/upload-and-index", response_model=IndexResponse, tags=["Indexing"])
async def upload_and_index(file: UploadFile = File(...)):
    """
    Upload a PDF file and index it immediately.
    Useful for testing without copying files into the container.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    upload_dir = "data/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    save_path = os.path.join(upload_dir, file.filename)

    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    logger.info("Uploaded PDF saved to %s", save_path)

    try:
        count = index_pdf(save_path)
        return IndexResponse(
            message="PDF uploaded and indexed successfully.",
            chunks_indexed=count,
            pdf_path=save_path,
        )
    except Exception as e:
        logger.error("Upload/indexing error: %s", e)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")


@app.post("/query", response_model=QueryResponse, tags=["Query"])
def query_document(request: QueryRequest):
    """
    Ask a question about the indexed PDF.

    Pipeline:
    1. Embed the question
    2. Retrieve top-k relevant chunks from ChromaDB
    3. Inject chunks into LLM prompt
    4. Return grounded answer + source pages
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1 — Retrieve
    try:
        chunks = retrieve_chunks(request.question, top_k=request.top_k)
    except Exception as e:
        logger.error("Retrieval error: %s", e)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant content found. Have you indexed a PDF yet? Call /index first.",
        )

    # Step 2 — Generate
    try:
        answer = generate_answer(request.question, chunks)
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error("Generation error: %s", e)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=[
            ChunkResult(text=c["text"], page=c["page"], score=c["score"])
            for c in chunks
        ],
    )
