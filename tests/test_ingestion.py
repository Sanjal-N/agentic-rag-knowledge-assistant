"""Unit tests for PDF/Markdown ingestion, page metadata extraction, and overlap chunking."""

from pathlib import Path

import pytest

from app.services.ingestion import (
    chunk_text_with_overlap,
    parse_and_chunk_document,
)

SAMPLE_PDF = (
    Path(__file__).resolve().parent.parent
    / "eval"
    / "sample_docs"
    / "enterprise_rag_architecture.pdf"
)


def test_chunk_text_with_overlap_preserves_content() -> None:
    text = " ".join(f"Sentence number {i} explains vector indexing." for i in range(40))
    chunks = chunk_text_with_overlap(text, chunk_size=250, chunk_overlap=50)
    assert len(chunks) > 2
    assert all(len(c) <= 260 for c in chunks)
    # Adjacent chunks should share overlapping words
    overlap_words = set(chunks[0].split()[-8:]) & set(chunks[1].split()[:12])
    assert len(overlap_words) >= 2


def test_markdown_ingestion_preserves_page_breaks() -> None:
    md_bytes = b"# Section 1\npgvector stores dense embeddings.\f# Section 2\nRRF fuses rankings."
    file_type, page_count, chunks = parse_and_chunk_document("guide.md", md_bytes)
    assert file_type == "md"
    assert page_count == 2
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[0].filename == "guide.md"


def test_unsupported_extension_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_and_chunk_document("archive.zip", b"PK\x03\x04")


def test_bundled_sample_pdf_extracts_all_four_pages() -> None:
    if not SAMPLE_PDF.exists():
        pytest.skip("Sample PDF not yet generated")
    file_type, page_count, chunks = parse_and_chunk_document(
        SAMPLE_PDF.name,
        SAMPLE_PDF.read_bytes(),
        chunk_size=1000,
        chunk_overlap=200,
    )
    assert file_type == "pdf"
    assert page_count == 4
    pages_seen = {c.page_number for c in chunks}
    assert pages_seen == {1, 2, 3, 4}
