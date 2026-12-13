"""Unified LLM & Embedding provider supporting Google Gemini and OpenAI."""

from abc import ABC, abstractmethod
import json
import logging
import re
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when no valid LLM API key or provider is configured."""


class BaseLLMProvider(ABC):
    """Abstract interface for embeddings and LLM completions."""

    provider_name: str = "base"

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for a batch of texts."""

    def embed_query(self, text: str) -> list[float]:
        """Generate a dense vector embedding for a single query."""
        return self.embed_texts([text])[0]

    @abstractmethod
    def generate_text(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        """Generate a text response from system and user prompts."""

    def generate_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.0
    ) -> dict[str, Any]:
        """Generate and parse a JSON object from the LLM response."""
        raw = self.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        return extract_json_object(raw)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM output, stripping markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini provider using the official google-genai SDK."""

    provider_name = "gemini"

    def __init__(self, settings: Settings) -> None:
        if not settings.google_api_key:
            raise LLMConfigurationError(
                "GOOGLE_API_KEY is required when using the Gemini provider."
            )
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=settings.google_api_key)
        self._chat_model = settings.gemini_chat_model
        self._embedding_model = settings.gemini_embedding_model
        self._embedding_dim = settings.embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=texts,
            config=self._types.EmbedContentConfig(
                output_dimensionality=self._embedding_dim
            ),
        )
        return [list(emb.values) for emb in response.embeddings]

    def generate_text(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        response = self._client.models.generate_content(
            model=self._chat_model,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return (response.text or "").strip()


class OpenAILLMProvider(BaseLLMProvider):
    """OpenAI provider using the official openai SDK."""

    provider_name = "openai"

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is required when using the OpenAI provider."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=settings.openai_api_key)
        self._chat_model = settings.openai_chat_model
        self._embedding_model = settings.openai_embedding_model
        self._embedding_dim = settings.embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self._embedding_model,
            input=texts,
            dimensions=self._embedding_dim,
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]

    def generate_text(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> str:
        response = self._client.chat.completions.create(
            model=self._chat_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return (content or "").strip()


def get_llm_provider(settings: Settings | None = None) -> BaseLLMProvider:
    """Instantiate the configured LLM provider with clear fallback error handling."""
    cfg = settings or get_settings()
    provider = cfg.resolve_provider()
    if provider == "gemini":
        return GeminiLLMProvider(cfg)
    if provider == "openai":
        return OpenAILLMProvider(cfg)
    raise LLMConfigurationError(
        "No LLM API key is configured. Please set GOOGLE_API_KEY or OPENAI_API_KEY "
        "in your environment variables (or .env file)."
    )
