"""
tests/test_ingestion.py
-----------------------
Unit tests for chunking and extraction logic.
These tests do NOT call any LLM API — fast and free to run in CI.
"""

import pytest
from app.ingestion import chunk_text


# ── chunk_text ────────────────────────────────────────────────────────────────

def test_chunk_text_basic():
    """Short text fits in one chunk."""
    text = "Hello world"
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == "Hello world"


def test_chunk_text_splits_long_text():
    """Text longer than chunk_size is split into multiple chunks."""
    text = "word " * 300           # ~1 500 chars
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1


def test_chunk_text_overlap():
    """Consecutive chunks share overlapping content."""
    text = "A" * 1000
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    # The end of chunk[0] and start of chunk[1] should overlap by 50 chars
    assert chunks[0][-50:] == chunks[1][:50]


def test_chunk_text_no_empty_chunks():
    """No empty strings should appear in the output."""
    text = "  \n  some content  \n  "
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert all(len(c) > 0 for c in chunks)


def test_chunk_text_empty_string():
    """Empty input returns empty list."""
    chunks = chunk_text("", chunk_size=500, overlap=50)
    assert chunks == []


def test_chunk_respects_chunk_size():
    """No chunk should exceed chunk_size characters."""
    text = "x" * 2000
    CHUNK_SIZE = 300
    chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=30)
    for chunk in chunks:
        assert len(chunk) <= CHUNK_SIZE, f"Chunk too large: {len(chunk)}"


# ── retrieval schema ──────────────────────────────────────────────────────────

def test_retrieve_chunks_returns_expected_schema(monkeypatch):
    """
    Verify retrieve_chunks returns the correct shape without hitting a real DB.
    We monkeypatch the ChromaDB client.
    """
    from app import ingestion

    # Build a fake ChromaDB response
    fake_results = {
        "documents": [["Chunk about electric fields.", "Chunk about Gauss law."]],
        "metadatas": [[
            {"source": "physics.pdf", "page": 5, "chunk_index": 0},
            {"source": "physics.pdf", "page": 8, "chunk_index": 1},
        ]],
        "distances": [[0.1, 0.3]],
    }

    class FakeCollection:
        def query(self, **kwargs):
            return fake_results

    class FakeClient:
        def get_or_create_collection(self, **kwargs):
            return FakeCollection()

    monkeypatch.setattr(ingestion, "get_chroma_client", lambda: FakeClient())

    chunks = ingestion.retrieve_chunks("What is Gauss law?", top_k=2)

    assert len(chunks) == 2
    assert chunks[0]["text"] == "Chunk about electric fields."
    assert chunks[0]["page"] == 5
    assert 0 <= chunks[0]["score"] <= 1
