"""Topic discovery and assignment.

- ``bootstrap_topics``: one-time clustering of all threads into topics, named by
  the LLM, with centroids persisted to a 'topics' vector store.
- ``classify_thread``: incremental assignment of a (new) thread to the nearest
  existing topic(s); creates a new topic if nothing is similar enough.

Threads can belong to multiple topics (``ThreadTopic`` is many-to-many, weighted),
so a thread that spans subjects is assigned to each topic it clears the threshold for.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.connectors.base import to_naive_utc
from email_agent.db.models import Account, Message, Thread, ThreadTopic, Topic
from email_agent.enrich.client_key import derive_client_key, external_participants
from email_agent.enrich.cluster import cluster_vectors
from email_agent.enrich.embeddings import EmbeddingProvider
from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import TopicLabel
from email_agent.enrich.vectorstore import build_vector_store

TOPIC_PREFIX = "topic:"
_LABEL_SYSTEM = (
    "You name an email topic/project from a few related threads. Return a short, "
    "specific name (3-6 words) and a one-sentence description. Prefer the concrete "
    "project/subject over generic labels."
)
_MAX_LABEL_TOPICS = 2


def _embedding_center(
    settings: Settings, account_id: int, embedder: EmbeddingProvider
) -> np.ndarray:
    """The account's embedding 'cone center' — the mean of all its message vectors.

    Modern embedding models (Gemini, most sentence-transformers) place every vector
    in a narrow cone, so unrelated texts still score high cosine similarity and an
    absolute threshold collapses everything into one topic. Subtracting this common
    mean before comparing restores separability. Returns zeros when nothing is
    embedded yet, which makes centering a harmless no-op (e.g. the offline hashing
    embedder, whose vectors are already near-orthogonal)."""
    dim = embedder.ensure_dim()
    store = build_vector_store("messages", account_id, settings, dim=dim)
    mean = store.mean()
    return mean if mean is not None else np.zeros(dim, dtype=np.float32)


def _center(vectors: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Subtract ``mean`` and re-normalize. Accepts a single vector or a matrix;
    always returns a 2-D (n, dim) float32 array of unit vectors."""
    centered = np.atleast_2d(vectors).astype(np.float32) - mean
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (centered / norms).astype(np.float32)


def _thread_repr(
    session: Session,
    thread: Thread,
    settings: Settings | None = None,
    account: Account | None = None,
    max_chars: int = 1200,
) -> str:
    parts = [thread.subject or ""]
    # External participants right after the subject so the client signal (who's on the
    # email) survives the char cap and shapes the embedding. Only when settings is given
    # (clustering/classification); the LLM name-fallback calls this without it.
    if settings is not None:
        people = external_participants(session, thread, settings, account)
        if people:
            parts.append("Participants: " + ", ".join(people))
    if thread.summary:
        parts.append(thread.summary)
    snippets = session.scalars(
        select(Message.snippet)
        .where(Message.thread_id == thread.id)
        .order_by(Message.sent_at)
        .limit(3)
    )
    parts.extend(s for s in snippets if s)
    return "\n".join(p for p in parts if p)[:max_chars]


def _client_display(client: str | None) -> str:
    """Human form of a client key for topic names ('kelly' -> 'Kelly')."""
    return (client or "").replace("-", " ").title()


def _label_topic(
    llm: LLMProvider, threads: list[Thread], client: str | None = None
) -> TopicLabel:
    text = "\n\n".join(
        f"Subject: {t.subject}\nSummary: {t.summary or ''}" for t in threads[:_MAX_LABEL_TOPICS]
    )
    try:
        label = llm.extract(TopicLabel, _LABEL_SYSTEM, text)
    except Exception:
        label = TopicLabel()
    if not label.name:
        label.name = (threads[0].subject if threads else "Untitled topic") or "Untitled topic"
    if client:  # "Dupli Detect" -> "Dupli Detect — Kelly"
        label.name = f"{label.name} — {_client_display(client)}"
    return label


def _max_last_at(threads: list[Thread]):
    times = [to_naive_utc(t.last_at) for t in threads if t.last_at]
    return max(times) if times else None


def bootstrap_topics(
    session: Session,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    account_id: int,
    settings: Settings | None = None,
) -> list[Topic]:
    settings = settings or get_settings()
    threads = list(session.scalars(select(Thread).where(Thread.account_id == account_id)))
    if not threads:
        return []
    account = session.get(Account, account_id)

    # Center thread vectors on the account's embedding cone before clustering, so the
    # threshold separates *topically* similar threads instead of the model's baseline.
    raw = embedder.embed([_thread_repr(session, t, settings, account) for t in threads])
    matrix = _center(raw, _embedding_center(settings, account_id, embedder))
    by_id = {t.id: t for t in threads}

    # Partition threads by client key, then cluster *within* each partition. Two clients
    # never share a cluster_vectors() call, so the same project for Kelly and Ingenico
    # can never merge — while distinct projects for one client still split by content.
    keys = {t.id: derive_client_key(session, t, settings, account, llm) for t in threads}
    buckets: dict[str | None, list[int]] = {}
    for i, t in enumerate(threads):
        buckets.setdefault(keys[t.id], []).append(i)

    store = build_vector_store("topics", account_id, settings, dim=embedder.ensure_dim())
    created: list[Topic] = []
    # Stable order (None last) keeps topic-id assignment reproducible.
    for client in sorted(buckets, key=lambda k: (k is None, k or "")):
        idxs = buckets[client]
        groups, centroids = cluster_vectors(
            [str(threads[i].id) for i in idxs], matrix[idxs], settings.cluster_threshold
        )
        for group_ids, centroid in zip(groups, centroids, strict=True):
            members = [by_id[int(tid)] for tid in group_ids]
            label = _label_topic(llm, members, client=client)
            topic = Topic(
                account_id=account_id,
                name=label.name,
                description=label.description,
                client=client,
                last_activity_at=_max_last_at(members),
            )
            session.add(topic)
            session.flush()
            for member in members:
                session.add(ThreadTopic(thread_id=member.id, topic_id=topic.id, weight=1.0))
            store.add([f"{TOPIC_PREFIX}{topic.id}"], centroid.reshape(1, -1))
            created.append(topic)

    store.save()
    return created


def classify_thread(
    session: Session,
    thread: Thread,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    settings: Settings | None = None,
) -> list[int]:
    """Assign a thread to existing topic(s) or create a new one. Returns topic ids.

    Scoped to ``thread.account_id``: the topics store is the account's own index, so
    a thread can only ever join or create topics belonging to its account.
    """
    settings = settings or get_settings()
    account_id = thread.account_id
    account = session.get(Account, account_id)
    client = derive_client_key(session, thread, settings, account, llm)
    # Center on the same cone as bootstrap, so the score is comparable to the stored
    # (also-centered) topic centroids and to ``cluster_threshold``.
    raw = embedder.embed([_thread_repr(session, thread, settings, account)])[0]
    vec = _center(raw, _embedding_center(settings, account_id, embedder))[0]
    store = build_vector_store("topics", account_id, settings, dim=embedder.ensure_dim())

    matches = [
        (int(vid[len(TOPIC_PREFIX) :]), score)
        for vid, score in store.search(vec, k=_MAX_LABEL_TOPICS)
        if score >= settings.cluster_threshold
    ]
    # Resolve matched centroids against the DB, then keep only SAME-CLIENT topics.
    # Two things happen here:
    #  - phantom pruning: the topics store is saved outside the DB transaction, so a
    #    rolled-back sync can leave centroids with no Topic row; joining one would
    #    insert an FK-violating ThreadTopic. Drop and prune those (self-healing).
    #  - client gating: a thread only joins a topic of the same client key (None==None
    #    for internal threads), so a Kelly project never absorbs an Ingenico thread.
    if matches:
        rows = session.execute(
            select(Topic.id, Topic.client).where(
                Topic.account_id == account_id,
                Topic.id.in_([tid for tid, _ in matches]),
            )
        ).all()
        client_by_id = {tid: tclient for tid, tclient in rows}
        phantom = [f"{TOPIC_PREFIX}{tid}" for tid, _ in matches if tid not in client_by_id]
        if phantom:
            store.remove(phantom)
        matches = [
            (tid, score)
            for tid, score in matches
            if tid in client_by_id and client_by_id[tid] == client
        ]

    assigned: list[int] = []
    if matches:
        for topic_id, score in matches:
            exists = session.get(ThreadTopic, {"thread_id": thread.id, "topic_id": topic_id})
            if exists is None:
                session.add(
                    ThreadTopic(thread_id=thread.id, topic_id=topic_id, weight=float(score))
                )
            _update_centroid(session, store, topic_id, vec)
            _touch_topic(session, topic_id, thread)
            assigned.append(topic_id)
    else:
        label = _label_topic(llm, [thread], client=client)
        topic = Topic(
            account_id=account_id,
            name=label.name,
            description=label.description,
            client=client,
            last_activity_at=to_naive_utc(thread.last_at),
        )
        session.add(topic)
        session.flush()
        session.add(ThreadTopic(thread_id=thread.id, topic_id=topic.id, weight=1.0))
        store.add([f"{TOPIC_PREFIX}{topic.id}"], vec.reshape(1, -1))
        assigned.append(topic.id)

    store.save()
    return assigned


def _update_centroid(session, store, topic_id: int, vec: np.ndarray) -> None:
    # Running mean weighted by the prior member count (approximate but stable).
    count = (
        session.scalar(
            select(func.count()).select_from(ThreadTopic).where(ThreadTopic.topic_id == topic_id)
        )
        or 1
    )
    current = store.get(f"{TOPIC_PREFIX}{topic_id}")
    blended = vec if current is None else (current * count + vec) / (count + 1)
    norm = np.linalg.norm(blended)
    store.add([f"{TOPIC_PREFIX}{topic_id}"], (blended / norm if norm else blended).reshape(1, -1))


def _touch_topic(session: Session, topic_id: int, thread: Thread) -> None:
    topic = session.get(Topic, topic_id)
    last = to_naive_utc(thread.last_at)
    if topic and last and (topic.last_activity_at is None or last > to_naive_utc(topic.last_activity_at)):
        topic.last_activity_at = last
