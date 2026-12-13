"""Hybrid retrieval combining pgvector cosine similarity and PostgreSQL full-text search via RRF."""

from collections import Counter
from dataclasses import dataclass
import math
import re

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.models import DocumentChunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass
class RetrievedChunk:
    """A candidate chunk returned by hybrid search."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    vector_score: float = 0.0
    keyword_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _tokenize(value: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(value) if len(tok) > 1]


def reciprocal_rank_fusion(
    vector_ranked: list[RetrievedChunk],
    keyword_ranked: list[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse two ranked lists using Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(vector_ranked, start=1):
        existing = merged.get(item.chunk_id)
        if existing is None:
            merged[item.chunk_id] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                content=item.content,
                vector_score=item.vector_score,
                keyword_score=0.0,
                rrf_score=1.0 / (rrf_k + rank),
            )
        else:
            existing.vector_score = max(existing.vector_score, item.vector_score)
            existing.rrf_score += 1.0 / (rrf_k + rank)

    for rank, item in enumerate(keyword_ranked, start=1):
        existing = merged.get(item.chunk_id)
        if existing is None:
            merged[item.chunk_id] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                content=item.content,
                vector_score=0.0,
                keyword_score=item.keyword_score,
                rrf_score=1.0 / (rrf_k + rank),
            )
        else:
            existing.keyword_score = max(existing.keyword_score, item.keyword_score)
            existing.rrf_score += 1.0 / (rrf_k + rank)

    fused = sorted(
        merged.values(),
        key=lambda c: (c.rrf_score, c.vector_score, c.keyword_score),
        reverse=True,
    )
    return fused[:top_k]


def _postgres_hybrid_search(
    db: Session,
    query: str,
    query_embedding: list[float],
    top_k: int,
    rrf_k: int,
    document_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Run pgvector cosine search + PostgreSQL tsvector full-text search and fuse with RRF."""
    candidate_limit = max(top_k * 2, 15)
    vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"

    doc_filter_sql = ""
    params: dict[str, object] = {
        "query_vec": vec_literal,
        "query_text": query,
        "limit": candidate_limit,
    }
    if document_ids:
        doc_filter_sql = "AND document_id = ANY(:doc_ids)"
        params["doc_ids"] = document_ids

    vector_sql = text(
        f"""
        SELECT id, document_id, filename, page_number, chunk_index, content,
               1 - (embedding <=> CAST(:query_vec AS vector)) AS score
        FROM document_chunks
        WHERE 1=1 {doc_filter_sql}
        ORDER BY embedding <=> CAST(:query_vec AS vector)
        LIMIT :limit
        """
    )
    vector_rows = db.execute(vector_sql, params).mappings().all()
    vector_ranked = [
        RetrievedChunk(
            chunk_id=row["id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page_number=int(row["page_number"]),
            chunk_index=int(row["chunk_index"]),
            content=row["content"],
            vector_score=max(0.0, float(row["score"])),
        )
        for row in vector_rows
    ]

    keyword_sql = text(
        f"""
        SELECT id, document_id, filename, page_number, chunk_index, content,
               ts_rank_cd(
                   to_tsvector('english', content),
                   websearch_to_tsquery('english', :query_text)
               ) AS score
        FROM document_chunks
        WHERE to_tsvector('english', content) @@ websearch_to_tsquery('english', :query_text)
        {doc_filter_sql}
        ORDER BY score DESC
        LIMIT :limit
        """
    )
    keyword_rows = db.execute(keyword_sql, params).mappings().all()
    keyword_ranked = [
        RetrievedChunk(
            chunk_id=row["id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page_number=int(row["page_number"]),
            chunk_index=int(row["chunk_index"]),
            content=row["content"],
            keyword_score=max(0.0, float(row["score"])),
        )
        for row in keyword_rows
    ]

    return reciprocal_rank_fusion(
        vector_ranked=vector_ranked,
        keyword_ranked=keyword_ranked,
        rrf_k=rrf_k,
        top_k=top_k,
    )


def _sqlite_hybrid_search(
    db: Session,
    query: str,
    query_embedding: list[float],
    top_k: int,
    rrf_k: int,
    document_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """In-Python cosine + BM25-style keyword search with RRF for SQLite/offline tests."""
    stmt = select(DocumentChunk)
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    rows = db.execute(stmt).scalars().all()
    if not rows:
        return []

    candidate_limit = max(top_k * 2, 15)

    # 1. Dense vector ranking
    vec_candidates: list[RetrievedChunk] = []
    for row in rows:
        sim = cosine_similarity(query_embedding, row.embedding or [])
        vec_candidates.append(
            RetrievedChunk(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                page_number=row.page_number,
                chunk_index=row.chunk_index,
                content=row.content,
                vector_score=sim,
            )
        )
    vec_candidates.sort(key=lambda c: c.vector_score, reverse=True)
    vector_ranked = vec_candidates[:candidate_limit]

    # 2. BM25-style keyword ranking
    query_tokens = _tokenize(query)
    doc_tokens_list = [_tokenize(row.content) for row in rows]
    num_docs = len(rows)
    avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(num_docs, 1)

    df: Counter[str] = Counter()
    for toks in doc_tokens_list:
        for unique_tok in set(toks):
            df[unique_tok] += 1

    k1 = 1.5
    b = 0.75
    kw_candidates: list[RetrievedChunk] = []
    for row, toks in zip(rows, doc_tokens_list):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for q_tok in query_tokens:
            freq = tf.get(q_tok, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (num_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-6))
        if score > 0.0:
            kw_candidates.append(
                RetrievedChunk(
                    chunk_id=row.id,
                    document_id=row.document_id,
                    filename=row.filename,
                    page_number=row.page_number,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    keyword_score=score,
                )
            )
    kw_candidates.sort(key=lambda c: c.keyword_score, reverse=True)
    keyword_ranked = kw_candidates[:candidate_limit]

    return reciprocal_rank_fusion(
        vector_ranked=vector_ranked,
        keyword_ranked=keyword_ranked,
        rrf_k=rrf_k,
        top_k=top_k,
    )


def hybrid_search(
    db: Session,
    query: str,
    query_embedding: list[float],
    top_k: int = 10,
    rrf_k: int = 60,
    document_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Execute hybrid retrieval appropriate for the active database dialect."""
    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        return _postgres_hybrid_search(
            db=db,
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            rrf_k=rrf_k,
            document_ids=document_ids,
        )
    return _sqlite_hybrid_search(
        db=db,
        query=query,
        query_embedding=query_embedding,
        top_k=top_k,
        rrf_k=rrf_k,
        document_ids=document_ids,
    )
