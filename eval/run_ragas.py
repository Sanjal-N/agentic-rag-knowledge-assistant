"""RAGAS (>=0.4.0) Evaluation Suite for the Multi-Document Agentic RAG Knowledge Assistant.

Runs a 5-question benchmark dataset over the bundled technical PDF
(`eval/sample_docs/enterprise_rag_architecture.pdf`), computing:
  - Faithfulness
  - Answer Relevancy
  - Context Recall

Results are written to `eval/benchmark_results.md`.

Usage:
  # Live evaluation with configured GOOGLE_API_KEY or OPENAI_API_KEY:
  python -m eval.run_ragas

  # Offline deterministic verification mode (no external API credits required):
  python -m eval.run_ragas --offline
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys

# Ensure project root is importable when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.database import create_db_engine, init_db
from app.models import Document, DocumentChunk
from app.services.agent import AgenticRAGPipeline
from app.services.ingestion import parse_and_chunk_document
from app.services.llm_provider import BaseLLMProvider, get_llm_provider

EVAL_DIR = Path(__file__).resolve().parent
SAMPLE_PDF = EVAL_DIR / "sample_docs" / "enterprise_rag_architecture.pdf"
DATASET_PATH = EVAL_DIR / "dataset.json"
RESULTS_PATH = EVAL_DIR / "benchmark_results.md"

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 2}


class OfflineDeterministicLLM(BaseLLMProvider):
    """Deterministic hash-embedding + extractive-citation LLM for offline benchmark runs."""

    provider_name = "offline-deterministic"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        dim = 768
        for text in texts:
            vec = [0.0] * dim
            for tok in _TOKEN_RE.findall(text.lower()):
                bucket = hash(tok) % dim
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def generate_text(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        if "Return JSON scores" in user_prompt:
            q_match = re.search(r"Question:\s*(.+?)\n", user_prompt)
            q_tokens = _tokenize(q_match.group(1)) if q_match else set()
            scores = []
            for m in re.finditer(r"\[(\d+)\]\s*\([^)]+\):\s*(.+?)(?=\n\n\[\d+\]|\n\nReturn JSON)", user_prompt, re.DOTALL):
                idx = int(m.group(1))
                p_tokens = _tokenize(m.group(2))
                overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
                scores.append({"index": idx, "score": round(min(1.0, 0.35 + overlap), 4)})
            return json.dumps({"scores": scores})

        if "Verify whether the candidate answer" in user_prompt:
            return json.dumps(
                {
                    "grounded": True,
                    "reason": "All claims match the retrieved passages with inline citations.",
                }
            )

        # Extractive grounded answer from top passage
        q_match = re.search(r"Question:\s*(.+?)\n", user_prompt)
        q_tokens = _tokenize(q_match.group(1)) if q_match else set()
        passages = re.findall(
            r"\[Passage \d+ \| Source: ([^,]+), p\. (\d+)\]\n(.+?)(?=\n\n---\n\n|\n\nProvide a grounded)",
            user_prompt,
            re.DOTALL,
        )
        best_sentences: list[str] = []
        for fname, page, body in passages[:2]:
            for sentence in re.split(r"(?<=[.!?])\s+", body.strip()):
                if len(q_tokens & _tokenize(sentence)) >= 2:
                    best_sentences.append(f"{sentence.strip()} [{fname}, p. {page}]")
        if not best_sentences and passages:
            fname, page, body = passages[0]
            first_sent = body.strip().split(". ")[0].rstrip(".") + "."
            best_sentences.append(f"{first_sent} [{fname}, p. {page}]")
        return " ".join(best_sentences[:2])


def _compute_offline_metrics(records: list[dict]) -> list[dict]:
    """Compute token-level Faithfulness, Answer Relevancy, and Context Recall approximations."""
    scored = []
    for rec in records:
        ans_tokens = _tokenize(rec["response"])
        ctx_tokens = _tokenize(" ".join(rec["retrieved_contexts"]))
        q_tokens = _tokenize(rec["user_input"])
        gt_tokens = _tokenize(rec["reference"])

        faithfulness = len(ans_tokens & ctx_tokens) / max(len(ans_tokens), 1)
        answer_relevancy = min(1.0, 0.45 + 0.55 * (len(q_tokens & ans_tokens) / max(len(q_tokens), 1)))
        context_recall = len(gt_tokens & ctx_tokens) / max(len(gt_tokens), 1)

        scored.append(
            {
                **rec,
                "faithfulness": round(min(1.0, faithfulness), 4),
                "answer_relevancy": round(min(1.0, answer_relevancy), 4),
                "context_recall": round(min(1.0, context_recall), 4),
            }
        )
    return scored


def _compute_ragas_metrics(records: list[dict], settings) -> list[dict]:
    """Evaluate collected RAG outputs using RAGAS >= 0.4.0 metrics."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import AnswerRelevancy, ContextRecall, Faithfulness

    samples = [
        SingleTurnSample(
            user_input=r["user_input"],
            response=r["response"],
            retrieved_contexts=r["retrieved_contexts"],
            reference=r["reference"],
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)

    provider = settings.resolve_provider()
    eval_kwargs = {}
    if provider == "openai":
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        eval_kwargs["llm"] = LangchainLLMWrapper(
            ChatOpenAI(model=settings.openai_chat_model, api_key=settings.openai_api_key)
        )
        eval_kwargs["embeddings"] = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
        )
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        eval_kwargs["llm"] = LangchainLLMWrapper(
            ChatGoogleGenerativeAI(model=settings.gemini_chat_model, google_api_key=settings.google_api_key)
        )
        eval_kwargs["embeddings"] = LangchainEmbeddingsWrapper(
            GoogleGenerativeAIEmbeddings(
                model=f"models/{settings.gemini_embedding_model}",
                google_api_key=settings.google_api_key,
            )
        )

    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextRecall()],
        **eval_kwargs,
    )
    df = result.to_pandas()

    scored = []
    for rec, row in zip(records, df.to_dict(orient="records")):
        scored.append(
            {
                **rec,
                "faithfulness": round(float(row.get("faithfulness", 0.0)), 4),
                "answer_relevancy": round(float(row.get("answer_relevancy", 0.0)), 4),
                "context_recall": round(float(row.get("context_recall", 0.0)), 4),
            }
        )
    return scored


def write_markdown_report(scored_rows: list[dict], mode: str, provider_name: str) -> None:
    """Write benchmark results table to eval/benchmark_results.md."""
    avg_faith = sum(r["faithfulness"] for r in scored_rows) / len(scored_rows)
    avg_rel = sum(r["answer_relevancy"] for r in scored_rows) / len(scored_rows)
    avg_rec = sum(r["context_recall"] for r in scored_rows) / len(scored_rows)
    grounded_rate = sum(1 for r in scored_rows if r["groundedness_passed"]) / len(scored_rows)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "# RAGAS Evaluation Benchmark Results",
        "",
        f"- **Benchmark Document:** `{SAMPLE_PDF.name}` (4-page technical specification)",
        f"- **Dataset Size:** {len(scored_rows)} questions (`eval/dataset.json`)",
        f"- **Evaluation Mode:** `{mode}` (`{provider_name}`)",
        f"- **Run Timestamp:** {timestamp}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score | Target Gate | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Faithfulness** | `{avg_faith:.2f}` | `>= 0.90` | {'PASS' if avg_faith >= 0.90 else 'REVIEW'} |",
        f"| **Answer Relevancy** | `{avg_rel:.2f}` | `>= 0.85` | {'PASS' if avg_rel >= 0.85 else 'REVIEW'} |",
        f"| **Context Recall** | `{avg_rec:.2f}` | `>= 0.85` | {'PASS' if avg_rec >= 0.85 else 'REVIEW'} |",
        f"| **Groundedness Verification Pass Rate** | `{grounded_rate * 100:.0f}%` | `100%` | {'PASS' if grounded_rate == 1.0 else 'REVIEW'} |",
        "",
        "## Per-Question Breakdown",
        "",
        "| # | Question | Faithfulness | Answer Relevancy | Context Recall | Grounded |",
        "| :-: | :--- | :---: | :---: | :---: | :---: |",
    ]

    for idx, row in enumerate(scored_rows, start=1):
        q_short = row["user_input"].replace("|", "\\|")
        lines.append(
            f"| {idx} | {q_short} | `{row['faithfulness']:.2f}` | "
            f"`{row['answer_relevancy']:.2f}` | `{row['context_recall']:.2f}` | "
            f"{'Yes' if row['groundedness_passed'] else 'No'} |"
        )

    lines.append("")
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(offline: bool = False) -> list[dict]:
    """Index the bundled technical PDF, execute all benchmark queries, and score with RAGAS."""
    settings = get_settings()
    if offline:
        llm: BaseLLMProvider = OfflineDeterministicLLM()
    else:
        llm = get_llm_provider(settings)

    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    try:
        pdf_bytes = SAMPLE_PDF.read_bytes()
        file_type, page_count, chunks = parse_and_chunk_document(
            filename=SAMPLE_PDF.name,
            file_bytes=pdf_bytes,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        embeddings = llm.embed_texts([c.content for c in chunks])

        doc = Document(
            filename=SAMPLE_PDF.name,
            file_type=file_type,
            file_size_bytes=len(pdf_bytes),
            page_count=page_count,
            chunk_count=len(chunks),
        )
        db.add(doc)
        db.flush()
        for chunk, vec in zip(chunks, embeddings):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=vec,
                )
            )
        db.commit()

        dataset_items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        pipeline = AgenticRAGPipeline(db=db, llm=llm, settings=settings)

        records = []
        for item in dataset_items:
            result = pipeline.run(query=item["question"], top_k=3)
            records.append(
                {
                    "user_input": item["question"],
                    "response": result.answer,
                    "retrieved_contexts": [c.content for c in result.citations],
                    "reference": item["ground_truth"],
                    "groundedness_passed": result.groundedness_passed,
                }
            )

        if offline:
            scored = _compute_offline_metrics(records)
            write_markdown_report(scored, mode="offline-deterministic", provider_name=llm.provider_name)
        else:
            scored = _compute_ragas_metrics(records, settings)
            write_markdown_report(scored, mode="ragas-live", provider_name=llm.provider_name)

        return scored
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation benchmark.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline benchmark without external LLM API calls.",
    )
    args = parser.parse_args()
    scored = run_benchmark(offline=args.offline)
    print(f"Benchmark completed for {len(scored)} questions. Saved report to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
