"""LLM provider abstraction.

All model calls go through ``LLMProvider`` so the rest of the app is provider-
agnostic. ``GeminiLLMProvider`` wraps LangChain's ``ChatGoogleGenerativeAI``;
``StubLLMProvider`` is a deterministic, offline implementation for tests and for
running the pipeline without a working API key.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel

from email_agent.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


def _content_text(content) -> str:
    """Gemini chat content may be a string or a list of content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict):
                out.append(part.get("text", "") or "")
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return str(content)


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Free-text completion (summaries, chat answers)."""

    @abstractmethod
    def extract(self, schema: type[T], system: str, user: str) -> T:
        """Structured extraction validated against ``schema``."""


class GeminiLLMProvider(LLMProvider):
    def __init__(self, model: str, api_key: str | None, temperature: float = 0.0):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._chat = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=temperature
        )

    def _messages(self, system: str, user: str):
        from langchain_core.messages import HumanMessage, SystemMessage

        return [SystemMessage(content=system), HumanMessage(content=user)]

    def complete(self, system: str, user: str) -> str:
        resp = self._chat.invoke(self._messages(system, user))
        return _content_text(resp.content)

    def extract(self, schema: type[T], system: str, user: str) -> T:
        structured = self._chat.with_structured_output(schema)
        return structured.invoke(self._messages(system, user))  # type: ignore[return-value]


class StubLLMProvider(LLMProvider):
    """Deterministic offline provider. Inject callables to script behavior in tests."""

    def __init__(
        self,
        complete_fn: Callable[[str, str], str] | None = None,
        extract_fn: Callable[[type[BaseModel], str, str], BaseModel] | None = None,
    ):
        self._complete_fn = complete_fn or (lambda system, user: user.strip()[:200])
        self._extract_fn = extract_fn

    def complete(self, system: str, user: str) -> str:
        return self._complete_fn(system, user)

    def extract(self, schema: type[T], system: str, user: str) -> T:
        if self._extract_fn is not None:
            return self._extract_fn(schema, system, user)  # type: ignore[return-value]
        return schema()  # schemas have defaults for every field


def build_llm_provider(settings: Settings | None = None, *, role: str = "chat") -> LLMProvider:
    """Construct the configured LLM provider. ``role`` selects chat vs synth model."""
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()
    model = settings.synth_model if role == "synth" else settings.chat_model
    if provider == "gemini":
        return GeminiLLMProvider(model=model, api_key=settings.gemini_api_key)
    if provider == "stub":
        return StubLLMProvider()
    raise ValueError(f"Unknown LLM provider: {provider!r}")
