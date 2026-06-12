"""Ask-your-email: retrieval-augmented Q&A with citations."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from email_agent.db.models import Message
from email_agent.db.scope import AccountIds
from email_agent.enrich.embeddings import EmbeddingProvider
from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import SearchQuery
from email_agent.enrich.vectorstore import VectorStore
from email_agent.features.query import parse_query
from email_agent.features.search import hybrid_search, hybrid_search_accounts, semantic_search

_SYSTEM = (
    "You answer questions about the user's email using ONLY the provided excerpts. "
    "Cite the excerpts you use with bracketed numbers like [1], [2]. "
    "If the excerpts do not contain the answer, say you don't have that information."
)


@dataclass
class ChatAnswer:
    answer: str
    sources: list[Message]


def _context(sources: list[Message]) -> str:
    blocks = []
    for i, m in enumerate(sources, start=1):
        when = m.sent_at.isoformat() if m.sent_at else "unknown date"
        body = (m.body_text or m.snippet or "").strip()[:1500]
        blocks.append(f"[{i}] Subject: {m.subject} | {when}\n{body}")
    return "\n\n".join(blocks)


def _answer_from_sources(question: str, sources: list[Message], llm: LLMProvider) -> ChatAnswer:
    if not sources:
        return ChatAnswer(answer="I couldn't find any matching email to answer from.", sources=[])
    user = f"Question: {question}\n\nEmail excerpts:\n{_context(sources)}"
    return ChatAnswer(answer=llm.complete(_SYSTEM, user), sources=sources)


def answer_question(
    session: Session,
    question: str,
    embedder: EmbeddingProvider,
    store: VectorStore,
    llm: LLMProvider,
    k: int = 6,
    account_ids: AccountIds | None = None,
) -> ChatAnswer:
    """Simple semantic-only RAG (no metadata filters)."""
    hits = semantic_search(session, question, embedder, store, k=k, account_ids=account_ids)
    return _answer_from_sources(question, [h.message for h in hits], llm)


def smart_answer(
    session: Session,
    question: str,
    embedder: EmbeddingProvider,
    store: VectorStore,
    llm: LLMProvider,
    k: int = 6,
    query: SearchQuery | None = None,
    account_ids: AccountIds | None = None,
) -> ChatAnswer:
    """Hybrid RAG: understand the question (sender/recipient/date/attachment/topic +
    content), filter + rank accordingly, then answer with citations.

    ``account_ids`` restricts retrieval (and therefore what the LLM ever sees) to
    those accounts — pass it for any multi-user caller."""
    q = query or parse_query(llm, question)
    hits = hybrid_search(session, q, embedder, store, k=k, account_ids=account_ids)
    return _answer_from_sources(question, [h.message for h in hits], llm)


def smart_answer_accounts(
    session: Session,
    question: str,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    account_ids: AccountIds,
    k: int = 6,
    query: SearchQuery | None = None,
    settings=None,
) -> ChatAnswer:
    """``smart_answer`` over several accounts' per-account vector stores.

    Retrieval is bounded to ``account_ids`` before the LLM sees anything, so the
    answer can never quote another tenant's mail."""
    q = query or parse_query(llm, question)
    hits = hybrid_search_accounts(session, q, embedder, account_ids, k=k, settings=settings)
    return _answer_from_sources(question, [h.message for h in hits], llm)
