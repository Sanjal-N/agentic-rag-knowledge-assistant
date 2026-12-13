"""End-to-end FastAPI integration tests using mocked LLM and in-memory database."""

from fastapi.testclient import TestClient


def test_health_and_ui_endpoints(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Agentic RAG Knowledge Assistant" in ui.text


def test_document_lifecycle_and_chat_query(client: TestClient) -> None:
    md_content = (
        b"# Architecture\n"
        b"PostgreSQL pgvector stores 768-dimensional embeddings with an HNSW cosine index.\f"
        b"# Groundedness\n"
        b"A LangGraph verification node audits claims before returning the final answer."
    )

    upload_res = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("system_design.md", md_content, "text/markdown"))],
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    assert upload_data["total_chunks_indexed"] == 2
    doc_id = upload_data["documents"][0]["id"]
    assert upload_data["documents"][0]["page_count"] == 2

    list_res = client.get("/api/v1/documents")
    assert list_res.status_code == 200
    list_data = list_res.json()
    assert list_data["total_documents"] == 1
    assert list_data["total_chunks"] == 2

    chat_res = client.post(
        "/api/v1/chat/query",
        json={"query": "How does pgvector index embeddings?", "top_k": 3},
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert chat_data["groundedness_passed"] is True
    assert "[system_design.md, p." in chat_data["answer"]
    assert len(chat_data["citations"]) >= 1
    assert chat_data["citations"][0]["filename"] == "system_design.md"

    del_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["chunks_removed"] == 2

    missing_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert missing_res.status_code == 404


def test_upload_rejects_unsupported_file_type(client: TestClient) -> None:
    res = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("malware.exe", b"MZ\x90\x00", "application/octet-stream"))],
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]
