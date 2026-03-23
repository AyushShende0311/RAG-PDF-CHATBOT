# 📚 RAG PDF Chatbot

A production-grade **Retrieval-Augmented Generation (RAG)** system that lets you ask natural language questions about any PDF document.

Built with **FastAPI**, **ChromaDB**, **HuggingFace Sentence Transformers**, and **Google Gemini 1.5 Flash** (with Anthropic Claude and OpenAI GPT-4o as fallbacks).

> **Why Gemini?** This project is designed for GCP deployments. Gemini runs natively on Vertex AI — same infrastructure, same IAM, same billing. No data leaves your GCP environment.

---

## 🏗️ Architecture

```
PDF Document
     │
     ▼
┌─────────────────────────────────────────────────┐
│                INDEXING PIPELINE                │
│                 (runs once)                     │
│                                                 │
│  PyMuPDF    Recursive Chunker   HuggingFace     │
│  Extractor ──▶ (500 chars,  ──▶ Embedder        │
│  (text/page)   50 overlap)      (all-MiniLM)    │
│                                      │          │
│                                      ▼          │
│                                 ChromaDB        │
│                               (Vector Store)    │
└─────────────────────────────────────────────────┘

User Question
     │
     ▼
┌─────────────────────────────────────────────────┐
│                 QUERY PIPELINE                  │
│                (runs per query)                 │
│                                                 │
│  Embed Query ──▶ Vector Search ──▶ Top-K Chunks │
│                                        │        │
│                                        ▼        │
│                             Prompt Construction │
│               [System prompt + Context + Query] │
│                                        │        │
│                                        ▼        │
│                          Google Gemini 1.5 Flash│
│                          (or Claude / GPT-4o)   │
│                                        │        │
│                                        ▼        │
│                         Grounded Answer +       │
│                         Source Page Numbers     │
└─────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Option A — Docker (recommended)

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/rag-pdf-chatbot.git
cd rag-pdf-chatbot

# 2. Add your PDF
cp your_document.pdf data/document.pdf

# 3. Set your Gemini API key
#    Get a free key at: https://aistudio.google.com/app/apikey
cp .env.example .env
# Edit .env → set GOOGLE_API_KEY=your_key_here

# 4. Start the app
docker-compose up --build

# 5. Open the interactive API docs
open http://localhost:8080/docs
```

### Option B — Local Python

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Gemini API key
export GOOGLE_API_KEY=your_google_api_key_here
export DEFAULT_PDF_PATH=data/document.pdf

# 3. Run the server
uvicorn main:app --reload --port 8080

# 4. Open the interactive API docs
open http://localhost:8080/docs
```

---

## 📡 API Endpoints

### `POST /index`
Index a PDF into the vector database.

```bash
curl -X POST "http://localhost:8080/index?pdf_path=data/document.pdf"
```

```json
{
  "message": "PDF indexed successfully.",
  "chunks_indexed": 1247,
  "pdf_path": "data/document.pdf"
}
```

---

### `POST /upload-and-index`
Upload a PDF and index it in one step.

```bash
curl -X POST "http://localhost:8080/upload-and-index" \
  -F "file=@your_document.pdf"
```

---

### `POST /query`
Ask a question about the indexed PDF.

```bash
curl -X POST "http://localhost:8080/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Gauss law?", "top_k": 5}'
```

```json
{
  "question": "What is Gauss law?",
  "answer": "Gauss's law states that the total electric flux through a closed surface equals 1/ε₀ times the total enclosed charge (Page 32).",
  "sources": [
    {"text": "Gauss's law: the net electric flux through...", "page": 32, "score": 0.94},
    {"text": "The electric flux Φ is defined as...", "page": 28, "score": 0.87}
  ]
}
```

---

### `GET /health`
Liveness probe for Docker and Cloud Run.

```bash
curl http://localhost:8080/health
# {"status": "ok"}
```

---

## 🧪 Running Tests

```bash
# Run all tests (no API keys required — LLM calls are mocked)
pytest tests/ -v

# Unit tests only
pytest tests/test_ingestion.py -v

# With coverage report
pytest tests/ --cov=app --cov-report=term-missing
```

---

## ☁️ Deploy to Google Cloud Run

```bash
# 1. Build and push Docker image
gcloud builds submit --tag gcr.io/YOUR_PROJECT/rag-pdf-chatbot

# 2. Store Gemini API key in Secret Manager (never use env vars directly)
gcloud secrets create google-api-key --data-file=- <<< "your_key_here"

# 3. Deploy to Cloud Run
gcloud run deploy rag-pdf-chatbot \
  --image gcr.io/YOUR_PROJECT/rag-pdf-chatbot \
  --platform managed \
  --region europe-west1 \
  --set-secrets GOOGLE_API_KEY=google-api-key:latest \
  --memory 2Gi \
  --allow-unauthenticated
```

---

## 📁 Project Structure

```
rag-pdf-chatbot/
├── app/
│   ├── ingestion.py          # PDF extraction, chunking, embedding, retrieval
│   └── generator.py          # LLM routing + prompt construction (Gemini/Claude/OpenAI)
├── tests/
│   ├── test_ingestion.py     # Unit tests — chunking & retrieval logic
│   └── test_api.py           # Integration tests — FastAPI endpoints (mocked)
├── data/
│   └── document.pdf          # Your PDF goes here
├── .github/
│   └── workflows/
│       └── ci-cd.yml         # GitHub Actions — lint → test → build → deploy
├── main.py                   # FastAPI app (endpoints: /index /query /health)
├── Dockerfile                # Multi-stage production build
├── docker-compose.yml        # One-command local setup
├── requirements.txt
├── .env.example              # Environment variable template
└── README.md
```

---

## 🔧 Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Google Gemini API key **(preferred)** |
| `ANTHROPIC_API_KEY` | — | Anthropic Claude key (fallback) |
| `OPENAI_API_KEY` | — | OpenAI GPT-4o key (fallback) |
| `DEFAULT_PDF_PATH` | `data/document.pdf` | PDF to auto-index on startup |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage location |

**Provider priority:** Gemini → Claude → OpenAI. The first key found is used.

---

## 🛠️ Tech Stack

| Component | Technology | Why |
|---|---|---|
| **API Framework** | FastAPI | Async, auto-docs, production standard |
| **PDF Extraction** | PyMuPDF (fitz) | Fast, accurate, handles complex layouts |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Free, local, no API calls needed |
| **Vector Database** | ChromaDB | Simple, persistent, easy to swap for Vertex AI Vector Search |
| **LLM (primary)** | Google Gemini 1.5 Flash | GCP-native, fast, cost-efficient |
| **LLM (fallback)** | Anthropic Claude / OpenAI GPT-4o | Multi-provider resilience |
| **Containerisation** | Docker + Docker Compose | Reproducible environments |
| **CI/CD** | GitHub Actions | Lint → test → build → push on every commit |
| **Testing** | pytest | Unit + integration tests, all LLM calls mocked |

---

## 📄 License

MIT
