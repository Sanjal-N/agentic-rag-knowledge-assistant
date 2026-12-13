"""Shared pytest fixtures: in-memory SQLite database, mocked LLM provider, and FastAPI TestClient."""

from collections.abc import Generator
import json
import math
import re

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes import get_llm_dependency
from app.database import create_db_engine, get_db, init_db
from app.main import create_app
from app.services.llm_provider import BaseLLMProvider

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class MockLLMProvider(BaseLLMProvider):
    """Deterministic offline LLM & embedding mock for fast unit/integration tests."""

    provider_name = "mock-llm"

    def __init__(self, fail_first_grounding: bool = False) -> None:
        self.fail_first_grounding = fail_first_grounding
        self.grounding_calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        dim = 768
        for text in texts:
            vec = [0.0] * dim
            for token in _TOKEN_RE.findall(text.lower()):
                idx = sum(ord(ch) for ch in token) % dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def generate_text(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        if "Return JSON scores" in user_prompt:
            indices = [int(m) for m in re.findall(r"\[(\d+)\]\s*\(", user_prompt)]
            scores = [
                {"index": idx, "score": round(max(0.1, 0.95 - idx * 0.08), 2)}
                for idx in indices
            ]
            return json.dumps({"scores": scores})

        if "Verify whether the candidate answer" in user_prompt:
            self.grounding_calls += 1
            if self.fail_first_grounding and self.grounding_calls == 1:
                return json.dumps(
                    {
                        "grounded": False,
                        "reason": "First draft contained an unverified claim.",
                    }
                )
            return json.dumps(
                {
                    "grounded": True,
                    "reason": "All claims are supported by the retrieved passages.",
                }
            )

        # Extract the first passage source for realistic inline citation
        match = re.search(
            r"\[Passage 0 \| Source: ([^,]+), p\. (\d+)\]\n(.+?)(?=\n\n---|\n\nProvide)",
            user_prompt,
            re.DOTALL,
        )
        if match:
            fname, page, content = match.group(1), match.group(2), match.group(3).strip()
            snippet = content.split(".")[0].strip()
            return f"Based on the indexed documentation, {snippet}. [{fname}, p. {page}]"
        return "No relevant context found."


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield a clean in-memory SQLite session for each test."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def mock_llm() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture()
def client(db_session: Session, mock_llm: MockLLMProvider) -> Generator[TestClient, None, None]:
    """Create a FastAPI TestClient wired to in-memory DB and mocked LLM."""
    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_dependency] = lambda: mock_llm

    with TestClient(app) as test_client:
        yield test_client
