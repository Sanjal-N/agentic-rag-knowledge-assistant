"""Pydantic v2 request and response schemas for the Agentic RAG API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentSummary(BaseModel):
    """Summary metadata for an indexed document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Response for listing all indexed documents."""

    documents: list[DocumentSummary]
    total_documents: int
    total_chunks: int


class UploadResponse(BaseModel):
    """Response returned after uploading and indexing one or more documents."""

    documents: list[DocumentSummary]
    total_chunks_indexed: int
    message: str


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document and its vectors."""

    deleted_id: str
    filename: str
    chunks_removed: int
    message: str


class ChatQueryRequest(BaseModel):
    """Request payload for querying the Agentic RAG pipeline."""

    query: str = Field(..., min_length=2, max_length=2000, description="User question")
    top_k: int = Field(default=5, ge=1, le=15, description="Max re-ranked chunks to use")
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval scope",
    )


class CitationItem(BaseModel):
    """A single cited source chunk returned alongside an answer."""

    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    snippet: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)


class ChatQueryResponse(BaseModel):
    """Structured response from the Agentic RAG pipeline."""

    answer: str
    citations: list[CitationItem]
    groundedness_passed: bool
    groundedness_reason: str
    provider_used: str
    pipeline_trace: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check response for cloud deployment readiness."""

    status: str
    database: str
    llm_provider: str
    version: str
