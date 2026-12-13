"""Document ingestion: PDF and Markdown parsing with exact page metadata and overlap chunking."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text for a single page of a document."""

    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text carrying exact source metadata."""

    filename: str
    page_number: int
    chunk_index: int
    content: str


def _normalize_whitespace(text: str) -> str:
    """Normalize line breaks and excessive whitespace while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(file_bytes: bytes) -> list[ExtractedPage]:
    """Extract text page-by-page from a PDF, preserving exact 1-based page numbers."""
    reader = PdfReader(BytesIO(file_bytes))
    pages: list[ExtractedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _normalize_whitespace(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))
    return pages


def extract_pages_from_markdown(file_bytes: bytes) -> list[ExtractedPage]:
    """Extract text from Markdown or plain text, splitting on form-feed page breaks if present."""
    decoded = file_bytes.decode("utf-8", errors="replace")
    raw_pages = decoded.split("\f")
    pages: list[ExtractedPage] = []
    for idx, raw_page in enumerate(raw_pages, start=1):
        cleaned = _normalize_whitespace(raw_page)
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))
    return pages


def extract_document_pages(filename: str, file_bytes: bytes) -> tuple[str, list[ExtractedPage]]:
    """Detect file type and extract pages with exact page numbers."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{filename}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return "pdf", extract_pages_from_pdf(file_bytes)
    return ext.lstrip("."), extract_pages_from_markdown(file_bytes)


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping chunks, snapping to sentence/word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, sentence, or word boundary
            window = cleaned[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("\n"),
                window.rfind(" "),
            )
            if split_pos > int(chunk_size * 0.4):
                end = start + split_pos + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def parse_and_chunk_document(
    filename: str,
    file_bytes: bytes,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[str, int, list[TextChunk]]:
    """Parse a document into overlapping chunks with filename, page_number, and chunk_index."""
    file_type, pages = extract_document_pages(filename, file_bytes)
    if not pages:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    chunks: list[TextChunk] = []
    chunk_idx = 0
    for page in pages:
        page_chunks = chunk_text_with_overlap(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for content in page_chunks:
            chunks.append(
                TextChunk(
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    content=content,
                )
            )
            chunk_idx += 1

    page_count = max(p.page_number for p in pages)
    return file_type, page_count, chunks
