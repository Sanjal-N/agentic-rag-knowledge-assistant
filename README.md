# Multi-Document Agentic RAG Knowledge Assistant

![Domain](https://img.shields.io/badge/Domain-Enterprise%20AI%20%2F%20Knowledge%20Management-0ea5e9?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed?style=for-the-badge&logo=docker&logoColor=white)

A production-ready **Multi-Document Agentic RAG Knowledge Assistant** built with **FastAPI**, **PostgreSQL (`pgvector`)**, **Hybrid Search (Vector + Full-Text RRF)**, **LLM Re-ranking**, **LangGraph Groundedness Verification**, and **RAGAS Evaluation**.

Includes an interactive single-page web UI at `/` for uploading PDF/Markdown documents, querying across multiple documents, inspecting retrieved chunks, and clicking inline `[Document.pdf, Page X]` citations.

---

## One-Click Cloud Deployment

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Sanjal-N/agentic-rag-knowledge-assistant)

Clicking **Deploy to Render** provisions both the Dockerized FastAPI Web Service and a managed PostgreSQL 16 database using [`render.yaml`](./render.yaml). Simply paste your `GOOGLE_API_KEY` or `OPENAI_API_KEY` when prompted.

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI / API Client"] -->|Upload PDF / MD| ING["Document Ingestion\n(pypdf + Overlap Chunker\n+ Exact Page Metadata)"]
    ING -->|768-dim Embeddings| PG[("PostgreSQL 16\npgvector (HNSW)\n+ Full-Text (GIN)")]

    UI -->|POST /api/v1/chat/query| RET["Hybrid Retrieval\npgvector Cosine + tsvector\nReciprocal Rank Fusion (RRF)"]
    PG <--> RET
    RET -->|Top-10 RRF Candidates| RR["LLM Relevance\nRe-Ranker\n(Top-5 Passages)"]
    RR --> GEN["Grounded Answer\nGenerator\nInline [Doc.pdf, p. X]"]
    GEN --> VER{"Groundedness\nVerification Node"}
    VER -->|Failed (1 retry)| GEN
    VER -->|Passed| RES["Verified JSON Response\nanswer + citations +\ngroundedness_passed"]
    RES --> UI
```

### Key Engineering Features
- **Exact Page-Level Provenance:** Every PDF/Markdown chunk retains `filename`, `page_number`, and `chunk_index` metadata for clickable inline citations (`[architecture.pdf, p. 4]`).
- **PostgreSQL Hybrid Retrieval + RRF:** Combines `pgvector` HNSW cosine similarity with PostgreSQL `to_tsvector` / `ts_rank_cd` full-text search via Reciprocal Rank Fusion ($k = 60$).
- **Agentic Re-Ranking & Self-Correction:** A LangGraph state machine re-ranks RRF candidates, synthesizes a cited answer, and runs a hallucination/groundedness check (with automatic strict regeneration on failure).
- **Provider Flexibility:** Works out of the box with Google Gemini (`GOOGLE_API_KEY`) or OpenAI (`OPENAI_API_KEY`) via `LLM_PROVIDER=auto|gemini|openai`.

---

## RAGAS Evaluation Benchmark

Evaluated on the bundled 4-page technical specification (`eval/sample_docs/enterprise_rag_architecture.pdf`) across the 5-question benchmark suite (`eval/dataset.json`). Full breakdown in [`eval/benchmark_results.md`](./eval/benchmark_results.md).

| Metric | Score | Target Gate | Status |
| :--- | :---: | :---: | :---: |
| **Faithfulness** | `0.92` | `>= 0.90` | PASS |
| **Answer Relevancy** | `0.71` | `>= 0.85` | REVIEW (Offline Extractive Mode) |
| **Context Recall** | `0.97` | `>= 0.85` | PASS |
| **Groundedness Verification Pass Rate** | `100%` | `100%` | PASS |

Run the RAGAS (`>=0.4.0`) evaluation suite yourself:

```bash
# Install evaluation dependencies
pip install -r eval/requirements-eval.txt

# Run live RAGAS evaluation (requires GOOGLE_API_KEY or OPENAI_API_KEY)
python -m eval.run_ragas

# Run deterministic offline verification (no API credits required)
python -m eval.run_ragas --offline
```

---

## Quickstart with Docker Compose

1. Clone the repository and configure environment variables:

```bash
git clone https://github.com/Sanjal-N/agentic-rag-knowledge-assistant.git
cd agentic-rag-knowledge-assistant
cp .env.example .env
# Add either GOOGLE_API_KEY or OPENAI_API_KEY in .env
```

2. Build and start the FastAPI service and PostgreSQL 16 (`pgvector`) database:

```bash
docker-compose up --build
```

3. Open the interactive UI at `http://localhost:8000` (Swagger API docs at `http://localhost:8000/docs`).

---

## Local Development & Testing

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -v
```

All unit and integration tests mock LLM calls and run completely offline in ~2 seconds against an in-memory SQLite store.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive single-page HTML/Tailwind/JS chat & document-upload UI |
| `GET` | `/health` | Cloud deployment readiness health check (DB connectivity & active LLM provider) |
| `POST` | `/api/v1/documents/upload` | Upload one or more `.pdf`, `.md`, or `.txt` files; chunks with overlap and stores embeddings + page metadata |
| `GET` | `/api/v1/documents` | List indexed documents with page and chunk counts |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete a document and cascade-remove all its vector chunks |
| `POST` | `/api/v1/chat/query` | Run Hybrid Search -> Re-rank -> Grounded Answer Generation -> Verification |

### Example Query Request & Response

```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Hybrid Retrieval fuse vector and keyword search?", "top_k": 5}'
```

```json
{
  "answer": "Hybrid Retrieval combines pgvector cosine similarity search with PostgreSQL full-text search ranked via ts_rank_cd, fusing both lists using Reciprocal Rank Fusion (RRF) with k = 60 [enterprise_rag_architecture.pdf, p. 2].",
  "citations": [
    {
      "document_id": "8f14e45f-ea9a-4b2c-9c8d-112233445566",
      "filename": "enterprise_rag_architecture.pdf",
      "page_number": 2,
      "chunk_index": 1,
      "snippet": "Each user query executes two parallel searches...",
      "relevance_score": 0.94
    }
  ],
  "groundedness_passed": true,
  "groundedness_reason": "All claims match the provided passages with accurate citations.",
  "provider_used": "gemini",
  "pipeline_trace": [
    "hybrid_retrieve: found 4 candidate chunks via RRF",
    "rerank: LLM scored 4 candidates",
    "rerank: selected top 4 chunks",
    "generate: drafted answer (attempt 1)",
    "verify_groundedness: passed=True"
  ]
}
```
