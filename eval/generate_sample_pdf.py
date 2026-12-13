"""Generate the bundled 4-page technical PDF used for RAGAS evaluation and demos."""

from pathlib import Path

from fpdf import FPDF

PAGES = [
    (
        "Page 1: Enterprise RAG Platform Overview",
        [
            "The Helios Enterprise Knowledge Platform provides grounded question answering across internal "
            "engineering specifications, compliance policies, and architecture runbooks. Every uploaded "
            "document is parsed page-by-page so that exact page numbers and filenames remain attached "
            "as immutable metadata on every indexed text chunk.",
            "Text chunking uses a default window of 1,000 characters with a 200-character overlap to "
            "preserve cross-sentence context while keeping token footprints compact. Chunk boundaries "
            "prefer paragraph breaks, sentence terminators, and whitespace to avoid mid-word splits.",
            "Vector embeddings are standardized at 768 dimensions and stored inside PostgreSQL 16 with "
            "the pgvector extension enabled. An HNSW index configured with vector_cosine_ops provides "
            "sub-20ms approximate nearest-neighbor lookups at enterprise scale.",
        ],
    ),
    (
        "Page 2: Hybrid Retrieval & Reciprocal Rank Fusion (RRF)",
        [
            "Pure dense vector retrieval can miss exact identifiers such as error codes, SKU numbers, "
            "and policy section IDs. Conversely, pure lexical search struggles with conceptual synonyms. "
            "Helios combines both paradigms through Hybrid Retrieval directly inside PostgreSQL.",
            "Each user query executes two parallel searches: (1) pgvector cosine similarity search over "
            "the HNSW index, and (2) PostgreSQL full-text search using a GIN index over "
            "to_tsvector('english', content) ranked with ts_rank_cd.",
            "The two ranked candidate lists are fused using Reciprocal Rank Fusion (RRF) with smoothing "
            "constant k = 60. The fused score for a chunk is the sum of 1 / (60 + rank_i) across each "
            "ranking list in which the chunk appears, producing robust top-10 candidate recall.",
        ],
    ),
    (
        "Page 3: Re-Ranking & Agentic Groundedness Verification",
        [
            "After Hybrid Retrieval returns up to 10 RRF candidates, an LLM relevance re-ranker scores "
            "each passage from 0.0 to 1.0 against the user query and selects the top 5 highest-scoring "
            "chunks. If structured scoring fails, the pipeline gracefully falls back to normalized RRF scores.",
            "The answer synthesis node generates a concise response using strictly the top 5 re-ranked "
            "passages and attaches inline citations in the format [filename, p. X] for every factual claim.",
            "Before returning the response to the caller, a dedicated Groundedness Verification node "
            "audits all claims against the retrieved chunks. If unsupported claims are detected, the "
            "LangGraph state machine triggers one strict regeneration retry to eliminate hallucinations.",
        ],
    ),
    (
        "Page 4: Deployment, Security & Evaluation SLOs",
        [
            "The service is packaged as a stateless Docker container listening dynamically on the $PORT "
            "environment variable (defaulting to 8000). Managed PostgreSQL with pgvector hosts all "
            "document metadata, full-text indexes, and vector embeddings.",
            "LLM credentials are externalized via environment variables supporting both Google Gemini "
            "(GOOGLE_API_KEY) and OpenAI (OPENAI_API_KEY), with automatic provider detection when "
            "LLM_PROVIDER=auto and clear HTTP 503 diagnostics when no API key is configured.",
            "Production release gates require RAGAS evaluation benchmarks to exceed 0.90 Faithfulness, "
            "0.85 Answer Relevancy, and 0.85 Context Recall on the golden technical benchmark suite.",
        ],
    ),
]


def build_sample_pdf(output_path: Path) -> None:
    """Create the multi-page technical sample PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for heading, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, heading, ln=True)
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            pdf.multi_cell(0, 7, para)
            pdf.ln(4)

    pdf.output(str(output_path))


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "sample_docs" / "enterprise_rag_architecture.pdf"
    build_sample_pdf(target)
    print(f"Generated sample PDF at: {target}")
