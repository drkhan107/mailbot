"""Embed messages into the vector store for semantic search / RAG.

Vector ids are namespaced (``msg:<id>``) so messages, threads, and topics can
share one store later. Only un-embedded messages are processed (incremental).
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.db.models import Message
from email_agent.enrich.embeddings import EmbeddingProvider
from email_agent.enrich.vectorstore import VectorStore

MESSAGE_PREFIX = "msg:"


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _message_text(message: Message) -> str:
    body = message.body_text or message.snippet or ""
    return f"{message.subject}\n{body}".strip()


def index_messages(
    session: Session,
    embedder: EmbeddingProvider,
    store: VectorStore,
    account_id: int,
    batch_size: int = 64,
) -> int:
    pending = list(
        session.scalars(
            select(Message).where(
                Message.account_id == account_id, Message.embedded_at.is_(None)
            )
        )
    )
    if not pending:
        return 0
    now = datetime.now(timezone.utc)
    count = 0
    for batch in _chunks(pending, batch_size):
        vectors = embedder.embed([_message_text(m) for m in batch])
        store.add([f"{MESSAGE_PREFIX}{m.id}" for m in batch], vectors)
        for m in batch:
            m.embedded_at = now
        count += len(batch)
    store.save()
    return count
