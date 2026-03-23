"""
tests/test_api.py
-----------------
Integration tests for FastAPI endpoints.
These tests use TestClient — no real HTTP server needed.
LLM and ChromaDB calls are monkeypatched so no API keys required.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


@pytest.fixture
def client():
    """
    Create a TestClient with the lifespan disabled
    so we don't attempt to auto-index on test startup.
    """
    # Patch index_pdf so startup lifespan doesn't fail
    with patch("main.index_pdf", return_value=10), \
         patch("os.path.exists", return_value=True):
        from main import app
        with TestClient(app) as c:
            yield c


# ── /health ───────────────────────────────────────────────────────────────────

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ── /query ────────────────────────────────────────────────────────────────────

def test_query_returns_answer(client):
    """
    /query should return an answer and source chunks.
    LLM and ChromaDB are mocked.
    """
    mock_chunks = [
        {"text": "Electric field is defined as force per unit charge.", "page": 12, "score": 0.91},
        {"text": "Coulomb's law describes the force between two charges.", "page": 14, "score": 0.87},
    ]
    mock_answer = "Electric field is force per unit charge (Page 12)."

    with patch("main.retrieve_chunks", return_value=mock_chunks), \
         patch("main.generate_answer", return_value=mock_answer):

        response = client.post("/query", json={"question": "What is electric field?", "top_k": 2})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == mock_answer
    assert data["question"] == "What is electric field?"
    assert len(data["sources"]) == 2
    assert data["sources"][0]["page"] == 12


def test_query_empty_question_rejected(client):
    """Pydantic validation should reject questions shorter than 3 chars."""
    response = client.post("/query", json={"question": "Hi"})
    assert response.status_code == 422   # Unprocessable Entity


def test_query_no_chunks_found(client):
    """If retrieval returns nothing, API should return 404."""
    with patch("main.retrieve_chunks", return_value=[]):
        response = client.post("/query", json={"question": "What is quantum entanglement?"})
    assert response.status_code == 404


# ── /index ────────────────────────────────────────────────────────────────────

def test_index_endpoint(client):
    with patch("main.index_pdf", return_value=342), \
         patch("os.path.exists", return_value=True):
        response = client.post("/index", params={"pdf_path": "data/document.pdf"})

    assert response.status_code == 200
    data = response.json()
    assert data["chunks_indexed"] == 342


def test_index_missing_pdf_returns_404(client):
    with patch("main.index_pdf", side_effect=FileNotFoundError("PDF not found")):
        response = client.post("/index", params={"pdf_path": "missing.pdf"})
    assert response.status_code == 404
