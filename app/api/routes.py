"""FastAPI routes for document management and Agentic RAG querying."""

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import get_db
from app.models import Document, DocumentChunk
from app.schemas import (
    ChatQueryRequest,
    ChatQueryResponse,
    CitationItem,
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentSummary,
    UploadResponse,
)
from app.services.agent import AgenticRAGPipeline
from app.services.ingestion import parse_and_chunk_document
from app.services.llm_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
    get_llm_provider,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["rag"])


def get_llm_dependency(
    settings: Settings = Depends(get_settings),
) -> BaseLLMProvider:
    """Resolve active LLM provider, returning HTTP 503 with actionable guidance if unconfigured."""
    try:
        return get_llm_provider(settings)
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index one or more PDF or Markdown documents",
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    llm: BaseLLMProvider = Depends(get_llm_dependency),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF or Markdown file must be uploaded.",
        )

    indexed_docs: list[DocumentSummary] = []
    total_chunks_indexed = 0

    for upload in files:
        filename = upload.filename or "untitled.txt"
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty.",
            )

        try:
            file_type, page_count, chunks = parse_and_chunk_document(
                filename=filename,
                file_bytes=raw_bytes,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        try:
            embeddings = llm.embed_texts([c.content for c in chunks])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Embedding generation failed for '%s'", filename)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding generation failed for '{filename}': {exc}",
            ) from exc

        doc = Document(
            filename=filename,
            file_type=file_type,
            file_size_bytes=len(raw_bytes),
            page_count=page_count,
            chunk_count=len(chunks),
        )
        db.add(doc)
        db.flush()

        for chunk, vector in zip(chunks, embeddings):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=vector,
                )
            )

        db.commit()
        db.refresh(doc)

        indexed_docs.append(DocumentSummary.model_validate(doc))
        total_chunks_indexed += len(chunks)

    return UploadResponse(
        documents=indexed_docs,
        total_chunks_indexed=total_chunks_indexed,
        message=f"Successfully indexed {len(indexed_docs)} document(s) into {total_chunks_indexed} vector chunks.",
    )


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all indexed documents and their chunk counts",
)
def list_documents(db: Session = Depends(get_db)) -> DocumentListResponse:
    docs = (
        db.execute(select(Document).order_by(Document.created_at.desc()))
        .scalars()
        .all()
    )
    summaries = [DocumentSummary.model_validate(d) for d in docs]
    total_chunks = sum(d.chunk_count for d in summaries)
    return DocumentListResponse(
        documents=summaries,
        total_documents=len(summaries),
        total_chunks=total_chunks,
    )


@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and all its vector chunks",
)
def delete_document(
    doc_id: str,
    db: Session = Depends(get_db),
) -> DeleteDocumentResponse:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )

    filename = doc.filename
    chunks_removed = doc.chunk_count
    db.delete(doc)
    db.commit()

    return DeleteDocumentResponse(
        deleted_id=doc_id,
        filename=filename,
        chunks_removed=chunks_removed,
        message=f"Deleted '{filename}' and removed {chunks_removed} vector chunk(s).",
    )


@router.post(
    "/chat/query",
    response_model=ChatQueryResponse,
    summary="Query the Agentic RAG pipeline with hybrid search, re-ranking, and groundedness verification",
)
def chat_query(
    payload: ChatQueryRequest,
    db: Session = Depends(get_db),
    llm: BaseLLMProvider = Depends(get_llm_dependency),
    settings: Settings = Depends(get_settings),
) -> ChatQueryResponse:
    pipeline = AgenticRAGPipeline(db=db, llm=llm, settings=settings)
    try:
        result = pipeline.run(
            query=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agentic RAG pipeline failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"RAG pipeline execution failed: {exc}",
        ) from exc

    citations = [
        CitationItem(
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            snippet=c.content[:420] + ("..." if len(c.content) > 420 else ""),
            relevance_score=round(max(0.0, min(1.0, c.rerank_score)), 4),
        )
        for c in result.citations
    ]

    return ChatQueryResponse(
        answer=result.answer,
        citations=citations,
        groundedness_passed=result.groundedness_passed,
        groundedness_reason=result.groundedness_reason,
        provider_used=result.provider_used,
        pipeline_trace=result.pipeline_trace,
    )
