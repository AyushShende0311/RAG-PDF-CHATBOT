"""
ingestion.py
------------
Handles loading, extracting, chunking, and indexing a PDF into ChromaDB.
"""

import os
import logging
from typing import List, Dict
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 50        # overlap between consecutive chunks
COLLECTION_NAME = "pdf_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # free, local HuggingFace model


# ── ChromaDB client (module-level singleton) ─────────────────────────────────
def get_chroma_client() -> chromadb.Client:
    """Return a persistent ChromaDB client stored on disk."""
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    return chromadb.PersistentClient(path=persist_dir)


def get_collection(client: chromadb.Client) -> chromadb.Collection:
    """Return (or create) the vector collection with a local embedding function."""
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


# ── PDF text extraction ───────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text page-by-page from a PDF file.

    Returns a list of dicts:
        {"page": int, "text": str}
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:                          # skip blank pages
            pages.append({"page": page_num, "text": text})

    logger.info("Extracted text from %d pages (source: %s)", len(pages), pdf_path)
    return pages


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping fixed-size character chunks.
    Overlap prevents important context from being cut at boundaries.
    """
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap          # slide window with overlap
    return chunks


# ── Indexing pipeline ─────────────────────────────────────────────────────────
def index_pdf(pdf_path: str) -> int:
    """
    Full indexing pipeline:
        extract → chunk → embed → store in ChromaDB.

    Returns the total number of chunks indexed.
    """
    client = get_chroma_client()
    collection = get_collection(client)

    # Avoid re-indexing the same file
    existing = collection.get(where={"source": pdf_path})
    if existing["ids"]:
        logger.info("PDF already indexed (%d chunks). Skipping.", len(existing["ids"]))
        return len(existing["ids"])

    pages = extract_text_from_pdf(pdf_path)

    documents, metadatas, ids = [], [], []
    chunk_index = 0

    for page_data in pages:
        chunks = chunk_text(page_data["text"])
        for chunk in chunks:
            chunk_id = f"chunk_{chunk_index}"
            documents.append(chunk)
            metadatas.append({
                "source": pdf_path,
                "page": page_data["page"],
                "chunk_index": chunk_index,
            })
            ids.append(chunk_id)
            chunk_index += 1

    # ChromaDB batch limit is 5 461 — split into batches just in case
    BATCH_SIZE = 500
    for i in range(0, len(documents), BATCH_SIZE):
        collection.add(
            documents=documents[i : i + BATCH_SIZE],
            metadatas=metadatas[i : i + BATCH_SIZE],
            ids=ids[i : i + BATCH_SIZE],
        )

    logger.info("Indexed %d chunks from %s", chunk_index, pdf_path)
    return chunk_index


# ── Retrieval ─────────────────────────────────────────────────────────────────
def retrieve_chunks(query: str, top_k: int = 5) -> List[Dict]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Returns a list of dicts:
        {"text": str, "source": str, "page": int, "score": float}
    """
    client = get_chroma_client()
    collection = get_collection(client)

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", ""),
            "page": meta.get("page", -1),
            "score": round(1 - dist, 4),   # cosine similarity (1 = identical)
        })

    return chunks
