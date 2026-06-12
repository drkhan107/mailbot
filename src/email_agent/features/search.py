"""Search over email: semantic, structured (metadata), and hybrid.

- ``resolve_people`` maps a name fragment ("Alice", "Mudasir") to Person rows.
- ``hybrid_search`` applies hard metadata filters (sender/recipient/date/attachment/
  topic) in SQL, then ranks the surviving candidates by semantic similarity (or by
  recency when there's no semantic part). This is what makes
  "the deck Alice sent me last month" a precise query.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from email_agent.connectors.base import to_naive_utc
from email_agent.db.models import (
    Attachment,
    Message,
    Participant,
    Person,
    Role,
    ThreadTopic,
    Topic,
)
from email_agent.db.scope import AccountIds, account_filter
from email_agent.enrich.embeddings import EmbeddingProvider
from email_agent.enrich.indexer import MESSAGE_PREFIX
from email_agent.enrich.schemas import SearchQuery
from email_agent.enrich.vectorstore import VectorStore


@dataclass
class SearchHit:
    message: Message
    score: float


# --- people resolution -----------------------------------------------------


def resolve_people(
    session: Session, name: str, account_ids: AccountIds | None = None
) -> list[Person]:
    """Fuzzy-match a name fragment against display names and email addresses."""
    n = (name or "").strip().lower()
    if not n:
        return []
    like = f"%{n}%"
    query = select(Person).where(
        or_(
            func.lower(func.coalesce(Person.display_name, "")).like(like),
            func.lower(Person.email).like(like),
        )
    )
    if account_ids is not None:
        query = query.where(account_filter(Person, account_ids))
    return list(session.scalars(query))


# --- semantic-only (kept for simple callers/back-compat) -------------------


def semantic_search(
    session: Session,
    query: str,
    embedder: EmbeddingProvider,
    store: VectorStore,
    k: int = 5,
    account_ids: AccountIds | None = None,
) -> list[SearchHit]:
    if len(store) == 0:
        return []
    allowed = _allowed_account_set(account_ids)
    qvec = embedder.embed([query])[0]
    hits: list[SearchHit] = []
    for vid, score in store.search(qvec, k=k):
        if not vid.startswith(MESSAGE_PREFIX):
            continue
        message = session.get(Message, int(vid[len(MESSAGE_PREFIX) :]))
        if message is not None and (allowed is None or message.account_id in allowed):
            hits.append(SearchHit(message=message, score=score))
    return hits


def _allowed_account_set(account_ids: AccountIds | None) -> set[int] | None:
    if account_ids is None:
        return None
    return {account_ids} if isinstance(account_ids, int) else set(account_ids)


# --- hybrid (metadata filter + semantic rank) ------------------------------


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        from dateutil import parser as dateparser

        return to_naive_utc(dateparser.parse(value))
    except (ValueError, OverflowError, TypeError):
        return None


def _ids_for_role(
    session: Session, names: list[str], role: Role, account_ids: AccountIds | None = None
) -> set[int]:
    person_ids: set[int] = set()
    for name in names:
        person_ids.update(p.id for p in resolve_people(session, name, account_ids))
    if not person_ids:
        return set()  # a name was given but matched nobody -> empty constraint
    return set(
        session.scalars(
            select(Participant.message_id).where(
                Participant.person_id.in_(person_ids), Participant.role == role
            )
        )
    )


def candidate_message_ids(
    session: Session, q: SearchQuery, account_ids: AccountIds | None = None
) -> set[int] | None:
    """Message ids satisfying all hard filters, or None if no filters are set.

    ``account_ids`` is itself a hard filter: when given, only messages in those
    accounts can ever be candidates (tenant isolation happens *before* ranking,
    so scoped callers never even score another account's mail).
    """
    constraints: list[set[int]] = []

    if account_ids is not None:
        constraints.append(
            set(session.scalars(select(Message.id).where(account_filter(Message, account_ids))))
        )

    if q.from_names:
        constraints.append(_ids_for_role(session, q.from_names, Role.FROM, account_ids))
    if q.to_names:
        constraints.append(_ids_for_role(session, q.to_names, Role.TO, account_ids))
    if q.cc_names:
        constraints.append(_ids_for_role(session, q.cc_names, Role.CC, account_ids))

    date_from, date_to = _parse_date(q.date_from), _parse_date(q.date_to)
    if date_from or date_to:
        stmt = select(Message.id)
        if date_from:
            stmt = stmt.where(Message.sent_at >= date_from)
        if date_to:
            stmt = stmt.where(Message.sent_at <= datetime.combine(date_to.date(), time.max))
        constraints.append(set(session.scalars(stmt)))

    if q.has_attachment:
        constraints.append(set(session.scalars(select(Attachment.message_id))))

    if q.topic_hint:
        topic_ids = [
            t.id
            for t in session.scalars(
                select(Topic).where(func.lower(Topic.name).like(f"%{q.topic_hint.lower()}%"))
            )
        ]
        if topic_ids:
            constraints.append(
                set(
                    session.scalars(
                        select(Message.id)
                        .join(ThreadTopic, ThreadTopic.thread_id == Message.thread_id)
                        .where(ThreadTopic.topic_id.in_(topic_ids))
                    )
                )
            )
        else:
            constraints.append(set())

    if not constraints:
        return None
    return set.intersection(*constraints)


def hybrid_search_accounts(
    session: Session,
    q: SearchQuery,
    embedder: EmbeddingProvider,
    account_ids: AccountIds,
    k: int = 10,
    settings=None,
) -> list[SearchHit]:
    """Hybrid search across several accounts' (separate) vector stores.

    Vector indexes are per-account (see ``build_vector_store``), so a user with
    multiple mailboxes searches each store and the ranked results are merged.
    Ties (e.g. the no-semantic-text recency path scores 0.0) fall back to recency.
    """
    from email_agent.enrich.vectorstore import build_vector_store

    ids = [account_ids] if isinstance(account_ids, int) else list(account_ids)
    hits: list[SearchHit] = []
    for account_id in ids:
        store = build_vector_store("messages", account_id, settings, dim=embedder.ensure_dim())
        hits.extend(hybrid_search(session, q, embedder, store, k=k, account_ids=account_id))
    epoch = datetime(1970, 1, 1)
    hits.sort(key=lambda h: (-h.score, -(h.message.sent_at or epoch).timestamp()))
    return hits[:k]


def hybrid_search(
    session: Session,
    q: SearchQuery,
    embedder: EmbeddingProvider,
    store: VectorStore,
    k: int = 10,
    account_ids: AccountIds | None = None,
) -> list[SearchHit]:
    candidates = candidate_message_ids(session, q, account_ids)

    pairs: list[tuple[int, float]] = []
    if q.semantic_text:
        qvec = embedder.embed([q.semantic_text])[0]
        if candidates is None:
            for vid, score in store.search(qvec, k=k):
                if vid.startswith(MESSAGE_PREFIX):
                    pairs.append((int(vid[len(MESSAGE_PREFIX) :]), score))
        else:
            for mid in candidates:
                vec = store.get(f"{MESSAGE_PREFIX}{mid}")
                if vec is not None:
                    pairs.append((mid, float(vec @ qvec)))
            pairs.sort(key=lambda x: -x[1])
            pairs = pairs[:k]
    else:
        # No semantic part -> rank the (filtered) set by recency.
        stmt = select(Message.id).order_by(Message.sent_at.desc()).limit(k)
        if candidates is not None:
            stmt = (
                select(Message.id)
                .where(Message.id.in_(candidates))
                .order_by(Message.sent_at.desc())
                .limit(k)
            )
        pairs = [(mid, 0.0) for mid in session.scalars(stmt)]

    hits: list[SearchHit] = []
    for mid, score in pairs:
        message = session.get(Message, mid)
        if message is not None:
            hits.append(SearchHit(message=message, score=score))
    return hits
