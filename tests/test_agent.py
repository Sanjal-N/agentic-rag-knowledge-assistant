"""Unit tests for the Agentic RAG workflow (re-ranking, citations, groundedness retry)."""

from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.services.agent import AgenticRAGPipeline
from tests.conftest import MockLLMProvider


def _seed_single_chunk(db: Session, llm: MockLLMProvider) -> None:
    doc = Document(
        filename="architecture.pdf",
        file_type="pdf",
        file_size_bytes=512,
        page_count=4,
        chunk_count=1,
    )
    db.add(doc)
    db.flush()
    text = "The RAG pipeline executes Hybrid Retrieval with RRF k=60 followed by LLM re-ranking."
    db.add(
        DocumentChunk(
            document_id=doc.id,
            filename="architecture.pdf",
            page_number=4,
            chunk_index=0,
            content=text,
            embedding=llm.embed_query(text),
        )
    )
    db.commit()


def test_agentic_pipeline_generates_cited_grounded_answer(
    db_session: Session,
    mock_llm: MockLLMProvider,
) -> None:
    _seed_single_chunk(db_session, mock_llm)
    pipeline = AgenticRAGPipeline(db=db_session, llm=mock_llm)
    result = pipeline.run("How does Hybrid Retrieval work?", top_k=3)

    assert "[architecture.pdf, p. 4]" in result.answer
    assert result.groundedness_passed is True
    assert len(result.citations) == 1
    assert result.citations[0].page_number == 4
    assert any("verify_groundedness" in step for step in result.pipeline_trace)


def test_agentic_pipeline_retries_once_when_grounding_fails(db_session: Session) -> None:
    retrying_llm = MockLLMProvider(fail_first_grounding=True)
    _seed_single_chunk(db_session, retrying_llm)

    pipeline = AgenticRAGPipeline(db=db_session, llm=retrying_llm)
    result = pipeline.run("What is the RRF constant?", top_k=3)

    assert retrying_llm.grounding_calls == 2
    assert result.groundedness_passed is True
    assert any("attempt 2" in step for step in result.pipeline_trace)


def test_agentic_pipeline_handles_empty_knowledge_base(
    db_session: Session,
    mock_llm: MockLLMProvider,
) -> None:
    pipeline = AgenticRAGPipeline(db=db_session, llm=mock_llm)
    result = pipeline.run("What is the SLA?", top_k=3)

    assert result.citations == []
    assert result.groundedness_passed is True
    assert "upload" in result.answer.lower()
