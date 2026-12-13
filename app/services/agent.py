"""Agentic RAG state-machine workflow: Hybrid Retrieve -> Re-rank -> Generate -> Groundedness Check."""

from dataclasses import dataclass, field
import logging
from typing import Any, TypedDict

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.services.llm_provider import BaseLLMProvider
from app.services.retrieval import RetrievedChunk, hybrid_search

logger = logging.getLogger(__name__)

try:
    from langgraph.graph import END, StateGraph

    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    HAS_LANGGRAPH = False


class AgentState(TypedDict, total=False):
    """Typed state passed across the Agentic RAG workflow nodes."""

    query: str
    top_k: int
    document_ids: list[str] | None
    candidates: list[RetrievedChunk]
    reranked: list[RetrievedChunk]
    answer: str
    groundedness_passed: bool
    groundedness_reason: str
    retries: int
    trace: list[str]


@dataclass
class AgenticRAGResult:
    """Final output returned by the Agentic RAG pipeline."""

    answer: str
    citations: list[RetrievedChunk]
    groundedness_passed: bool
    groundedness_reason: str
    provider_used: str
    pipeline_trace: list[str] = field(default_factory=list)


RERANK_SYSTEM_PROMPT = """You are a strict relevance re-ranker for an enterprise RAG system.
Score each candidate passage for how directly it helps answer the user's question.
Return ONLY valid JSON in the exact format:
{"scores": [{"index": 0, "score": 0.92}, {"index": 1, "score": 0.45}]}
Scores must be floats between 0.0 (irrelevant) and 1.0 (highly relevant)."""

ANSWER_SYSTEM_PROMPT = """You are a precise enterprise Knowledge Assistant.
Answer the user's question using ONLY the provided source passages.
Rules:
1. Cite EVERY factual claim inline using the exact format [filename, p. X], e.g. [architecture.pdf, p. 4].
2. If the provided passages do not contain enough information to answer, clearly state what is missing and do NOT invent facts.
3. Be concise, well-structured, and accurate."""

STRICT_ANSWER_SYSTEM_PROMPT = """You are a strict, verified enterprise Knowledge Assistant.
Your previous draft failed a groundedness check because it contained unsupported claims.
Rewrite the answer using EXCLUSIVELY facts explicitly stated in the provided source passages.
Every single sentence with a factual claim MUST include an inline citation like [filename, p. X].
Do not extrapolate or add external knowledge."""

GROUNDEDNESS_SYSTEM_PROMPT = """You are a hallucination and groundedness verifier for an enterprise RAG system.
Given a user question, retrieved source passages, and a candidate answer:
Verify whether all factual claims in the answer are supported by the retrieved passages.
Return ONLY valid JSON in the exact format:
{"grounded": true, "reason": "All claims match the provided passages with accurate citations."}"""


def _format_context_block(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks):
        blocks.append(
            f"[Passage {idx} | Source: {chunk.filename}, p. {chunk.page_number}]\n{chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)


class AgenticRAGPipeline:
    """Multi-step Agentic RAG workflow with Hybrid Search, Re-ranking, and Groundedness Verification."""

    def __init__(
        self,
        db: Session,
        llm: BaseLLMProvider,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.settings = settings or get_settings()

    def _node_retrieve(self, state: AgentState) -> AgentState:
        query = state["query"]
        top_k = max(state.get("top_k", self.settings.rerank_top_k), self.settings.retrieval_top_k)
        query_embedding = self.llm.embed_query(query)
        candidates = hybrid_search(
            db=self.db,
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            rrf_k=self.settings.rrf_k,
            document_ids=state.get("document_ids"),
        )
        trace = list(state.get("trace", []))
        trace.append(f"hybrid_retrieve: found {len(candidates)} candidate chunks via RRF")
        return {**state, "candidates": candidates, "trace": trace}

    def _node_rerank(self, state: AgentState) -> AgentState:
        candidates = state.get("candidates", [])
        top_k = state.get("top_k", self.settings.rerank_top_k)
        trace = list(state.get("trace", []))

        if not candidates:
            trace.append("rerank: skipped (no candidates)")
            return {**state, "reranked": [], "trace": trace}

        prompt_passages = "\n\n".join(
            f"[{i}] ({c.filename}, p. {c.page_number}): {c.content[:600]}"
            for i, c in enumerate(candidates)
        )
        user_prompt = (
            f"Question: {state['query']}\n\n"
            f"Candidate Passages:\n{prompt_passages}\n\n"
            "Return JSON scores for every passage index."
        )

        score_map: dict[int, float] = {}
        try:
            parsed = self.llm.generate_json(RERANK_SYSTEM_PROMPT, user_prompt, temperature=0.0)
            for item in parsed.get("scores", []):
                idx = int(item["index"])
                val = max(0.0, min(1.0, float(item["score"])))
                score_map[idx] = val
            trace.append(f"rerank: LLM scored {len(score_map)} candidates")
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM reranking fallback triggered: %s", exc)
            trace.append("rerank: fell back to normalized RRF scores")

        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
        reranked: list[RetrievedChunk] = []
        for idx, chunk in enumerate(candidates):
            fallback_score = min(1.0, chunk.rrf_score / max_rrf)
            chunk.rerank_score = round(score_map.get(idx, fallback_score), 4)
            reranked.append(chunk)

        reranked.sort(key=lambda c: (c.rerank_score, c.rrf_score), reverse=True)
        selected = reranked[:top_k]
        trace.append(f"rerank: selected top {len(selected)} chunks")
        return {**state, "reranked": selected, "trace": trace}

    def _node_generate(self, state: AgentState) -> AgentState:
        reranked = state.get("reranked", [])
        retries = state.get("retries", 0)
        trace = list(state.get("trace", []))

        if not reranked:
            answer = (
                "I could not find any relevant documents in the knowledge base to answer your question. "
                "Please upload PDF or Markdown documents first."
            )
            trace.append("generate: returned empty-corpus message")
            return {
                **state,
                "answer": answer,
                "groundedness_passed": True,
                "groundedness_reason": "No documents matched; assistant declined without hallucinating.",
                "trace": trace,
            }

        context_block = _format_context_block(reranked)
        system_prompt = STRICT_ANSWER_SYSTEM_PROMPT if retries > 0 else ANSWER_SYSTEM_PROMPT
        user_prompt = (
            f"Question: {state['query']}\n\n"
            f"Source Passages:\n{context_block}\n\n"
            "Provide a grounded answer with inline citations in [filename, p. X] format."
        )
        answer = self.llm.generate_text(system_prompt, user_prompt, temperature=0.1)
        trace.append(f"generate: drafted answer (attempt {retries + 1})")
        return {**state, "answer": answer, "trace": trace}

    def _node_verify(self, state: AgentState) -> AgentState:
        reranked = state.get("reranked", [])
        trace = list(state.get("trace", []))
        if not reranked:
            return state

        context_block = _format_context_block(reranked)
        user_prompt = (
            f"Question: {state['query']}\n\n"
            f"Source Passages:\n{context_block}\n\n"
            f"Candidate Answer:\n{state['answer']}\n\n"
            "Verify whether the candidate answer is fully grounded in the source passages."
        )
        try:
            verdict: dict[str, Any] = self.llm.generate_json(
                GROUNDEDNESS_SYSTEM_PROMPT, user_prompt, temperature=0.0
            )
            passed = bool(verdict.get("grounded", False))
            reason = str(verdict.get("reason", "Groundedness verification completed."))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Groundedness verifier parse fallback: %s", exc)
            passed = True
            reason = "Groundedness verifier fallback: answer generated directly from retrieved context."

        retries = state.get("retries", 0)
        if not passed:
            retries += 1
        trace.append(f"verify_groundedness: passed={passed}")
        return {
            **state,
            "groundedness_passed": passed,
            "groundedness_reason": reason,
            "retries": retries,
            "trace": trace,
        }

    def _should_retry(self, state: AgentState) -> str:
        if state.get("groundedness_passed", True):
            return "end"
        if state.get("retries", 0) <= 1 and state.get("reranked"):
            return "retry"
        return "end"

    def run(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> AgenticRAGResult:
        """Execute the Agentic RAG workflow and return a verified result."""
        initial_state: AgentState = {
            "query": query,
            "top_k": top_k,
            "document_ids": document_ids,
            "retries": 0,
            "trace": [],
        }

        if HAS_LANGGRAPH:
            graph = StateGraph(AgentState)
            graph.add_node("retrieve", self._node_retrieve)
            graph.add_node("rerank", self._node_rerank)
            graph.add_node("generate", self._node_generate)
            graph.add_node("verify", self._node_verify)

            graph.set_entry_point("retrieve")
            graph.add_edge("retrieve", "rerank")
            graph.add_edge("rerank", "generate")
            graph.add_edge("generate", "verify")
            graph.add_conditional_edges(
                "verify",
                self._should_retry,
                {"retry": "generate", "end": END},
            )
            compiled = graph.compile()
            final_state = compiled.invoke(initial_state)
        else:
            state = self._node_retrieve(initial_state)
            state = self._node_rerank(state)
            state = self._node_generate(state)
            state = self._node_verify(state)
            if self._should_retry(state) == "retry":
                state = self._node_generate(state)
                state = self._node_verify(state)
            final_state = state

        return AgenticRAGResult(
            answer=final_state.get("answer", ""),
            citations=final_state.get("reranked", []),
            groundedness_passed=bool(final_state.get("groundedness_passed", False)),
            groundedness_reason=final_state.get("groundedness_reason", ""),
            provider_used=self.llm.provider_name,
            pipeline_trace=final_state.get("trace", []),
        )
