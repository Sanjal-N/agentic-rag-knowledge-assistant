"""Unit tests for cosine similarity, Reciprocal Rank Fusion (RRF), and hybrid retrieval."""

from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.services.retrieval import (
    RetrievedChunk,
    cosine_similarity,
    hybrid_search,
    reciprocal_rank_fusion,
)
from tests.conftest import MockLLMProvider


def test_cosine_similarity_bounds() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_reciprocal_rank_fusion_boosts_consensus_chunk() -> None:
    c1 = RetrievedChunk("c1", "d1", "a.pdf", 1, 0, "chunk 1", vector_score=0.9)
    c2 = RetrievedChunk("c2", "d1", "a.pdf", 2, 1, "chunk 2", vector_score=0.85)
    c3 = RetrievedChunk("c3", "d1", "a.pdf", 3, 2, "chunk 3", keyword_score=2.5)

    # c2 appears in both vector (#2) and keyword (#1) lists -> should outrank c1 (#1 vector only)
    fused = reciprocal_rank_fusion(
        vector_ranked=[c1, c2],
        keyword_ranked=[c2, c3],
        rrf_k=60,
        top_k=3,
    )
    assert fused[0].chunk_id == "c2"
    assert fused[0].rrf_score > fused[1].rrf_score


def test_hybrid_search_returns_relevant_chunks_and_filters_by_doc(
    db_session: Session,
    mock_llm: MockLLMProvider,
) -> None:
    doc1 = Document(filename="rag.pdf", file_type="pdf", file_size_bytes=100, page_count=1, chunk_count=1)
    doc2 = Document(filename="hr.md", file_type="md", file_size_bytes=100, page_count=1, chunk_count=1)
    db_session.add_all([doc1, doc2])
    db_session.flush()

    texts = [
        "PostgreSQL pgvector uses HNSW cosine indexes and Reciprocal Rank Fusion.",
        "Annual vacation policy allows twenty paid days off per calendar year.",
    ]
    vecs = mock_llm.embed_texts(texts)

    db_session.add_all(
        [
            DocumentChunk(
                document_id=doc1.id,
                filename="rag.pdf",
                page_number=2,
                chunk_index=0,
                content=texts[0],
                embedding=vecs[0],
            ),
            DocumentChunk(
                document_id=doc2.id,
                filename="hr.md",
                page_number=1,
                chunk_index=0,
                content=texts[1],
                embedding=vecs[1],
            ),
        ]
    )
    db_session.commit()

    query = "How does pgvector Reciprocal Rank Fusion work?"
    results = hybrid_search(
        db=db_session,
        query=query,
        query_embedding=mock_llm.embed_query(query),
        top_k=5,
    )
    assert len(results) >= 1
    assert results[0].filename == "rag.pdf"
    assert results[0].page_number == 2

    filtered = hybrid_search(
        db=db_session,
        query=query,
        query_embedding=mock_llm.embed_query(query),
        top_k=5,
        document_ids=[doc2.id],
    )
    assert all(r.document_id == doc2.id for r in filtered)
