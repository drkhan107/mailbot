"""Operational-layer tests (offline): backfill window wiring, change-detection,
and incremental re-enrichment when new mail lands in an existing thread."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import func, select

from email_agent.config import Settings
from email_agent.connectors import build_connector
from email_agent.connectors.base import Address, NormalizedMessage
from email_agent.connectors.fixture import FixtureConnector
from email_agent.connectors.gmail import GmailConnector
from email_agent.db.models import Account, Message, Thread
from email_agent.db.session import init_db, reset_engine, session_scope
from email_agent.enrich import build_embedding_provider
from email_agent.enrich.llm import StubLLMProvider
from email_agent.enrich.schemas import ActionItemList, ThreadSummary, TopicLabel
from email_agent.ingest import ingest_message, sync_account
from email_agent.pipeline import enrich_incremental, threads_needing_enrichment

from conftest import make_account

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path, owner_emails=["me@example.com"])
    init_db(s)
    with session_scope(s) as session:
        account = make_account(session, config={"directory": str(FIXTURES)})
        sync_account(session, account, FixtureConnector(FIXTURES), s)
    yield s
    reset_engine()


def _stub_llm() -> StubLLMProvider:
    def extract_fn(schema, system, user):
        if schema is ThreadSummary:
            return ThreadSummary(summary="S", next_action="N")
        if schema is ActionItemList:
            return ActionItemList(items=[])
        if schema is TopicLabel:
            return TopicLabel()
        return schema()

    return StubLLMProvider(extract_fn=extract_fn)


# --- (a) backfill window ---------------------------------------------------


def test_gmail_backfill_query():
    conn = GmailConnector(token_json="{}", backfill_since=datetime(2026, 3, 1))
    assert "after:2026/03/01" in conn._effective_query()
    conn2 = GmailConnector(token_json="{}", query="in:inbox")
    assert conn2._effective_query() == "in:inbox"


def test_build_connector_passes_backfill_since():
    conn = build_connector(
        "imap", host="h", username="u", password="p", backfill_since=datetime(2026, 3, 1)
    )
    assert conn.backfill_since == datetime(2026, 3, 1)


# --- (c) change detection + incremental re-enrichment ----------------------


def test_threads_needing_enrichment_predicate(settings):
    with session_scope(settings) as session:
        aid = session.scalar(select(Account.id))
        session.add_all(
            [
                Thread(account_id=aid, subject="never", summary_at=None,
                       last_at=datetime(2026, 6, 2)),
                Thread(
                    account_id=aid,
                    subject="changed",
                    summary="x",
                    summary_at=datetime(2026, 6, 1),
                    last_at=datetime(2026, 6, 2),
                ),
                Thread(
                    account_id=aid,
                    subject="fresh",
                    summary="x",
                    summary_at=datetime(2026, 6, 3),
                    last_at=datetime(2026, 6, 2),
                ),
            ]
        )

    with session_scope(settings) as session:
        needing = {t.subject for t in threads_needing_enrichment(session)}
        # The 4 ingested fixture threads have no summary -> also need enrichment.
        assert "never" in needing
        assert "changed" in needing
        assert "fresh" not in needing


def test_incremental_reenriches_thread_on_new_mail(settings):
    embedder = build_embedding_provider(settings)
    llm = _stub_llm()

    # First pass: enrich everything.
    with session_scope(settings) as session:
        report = enrich_incremental(session, settings, embedder, llm)
        assert report.threads_enriched == 2
        assert report.cards_refreshed >= 1

    with session_scope(settings) as session:
        assert threads_needing_enrichment(session) == []

    # Simulate that the last summary happened a while ago, then a new reply
    # arrives after it (but before "now", so re-summarizing settles it).
    with session_scope(settings) as session:
        acme = session.scalar(select(Thread).where(Thread.subject_norm == "acme migration kickoff"))
        acme.summary_at = datetime(2026, 6, 5)

    with session_scope(settings) as session:
        account = session.scalar(select(Account).where(Account.name == "t"))
        reply = NormalizedMessage(
            provider_id="acme-reply-new",
            message_id="acme-3@example.com",
            in_reply_to="acme-2@example.com",
            references=["acme-1@acme.com", "acme-2@example.com"],
            subject="Re: Acme migration kickoff",
            sent_at=datetime(2026, 6, 6),  # newer than the last summary
            sender=Address(email="alice@acme.com", name="Alice"),
            to=[Address(email="me@example.com")],
            body_text="Attaching the full migration plan now.",
        )
        ingest_message(session, account, reply, settings)

    with session_scope(settings) as session:
        # The Acme thread is now flagged as changed.
        flagged = {t.subject for t in threads_needing_enrichment(session)}
        assert any("migration" in s.lower() for s in flagged)

    # Second pass: only the changed thread is re-enriched, and the new message embeds.
    with session_scope(settings) as session:
        report2 = enrich_incremental(session, settings, embedder, llm)
        assert report2.threads_enriched == 1

    with session_scope(settings) as session:
        assert threads_needing_enrichment(session) == []
        new_msg = session.scalar(select(Message).where(Message.provider_id == "acme-reply-new"))
        assert new_msg.embedded_at is not None
        # Still one Acme thread with 3 messages (no duplicate thread created).
        acme = session.scalar(select(Thread).where(Thread.subject_norm == "acme migration kickoff"))
        assert acme.message_count == 3


# --- (c2) classification resilience to a desynced topics store -------------


def test_classify_thread_ignores_phantom_centroids(settings):
    """A topics vector store left out of sync with the DB (e.g. by a rolled-back
    sync that persisted centroids the rollback then erased from the DB) must not
    crash classification with a FOREIGN KEY violation."""
    from email_agent.db.models import Topic
    from email_agent.enrich.topics import TOPIC_PREFIX, _thread_repr, classify_thread
    from email_agent.enrich.vectorstore import build_vector_store

    embedder = build_embedding_provider(settings)
    llm = _stub_llm()
    with session_scope(settings) as session:
        aid = session.scalar(select(Account.id))
        thread = session.scalars(select(Thread).where(Thread.account_id == aid)).first()
        # Seed a phantom centroid: a vector for a topic id with no DB row, identical
        # to the thread so it would be the top (and FK-violating) match.
        vec = embedder.embed([_thread_repr(session, thread)])
        store = build_vector_store("topics", aid, settings, dim=embedder.ensure_dim())
        store.add([f"{TOPIC_PREFIX}999"], vec)
        store.save()

        topic_ids = classify_thread(session, thread, embedder, llm, settings)
        # No crash, and the thread joins a real topic — never the phantom.
        assert topic_ids and 999 not in topic_ids
        assert all(session.get(Topic, tid) is not None for tid in topic_ids)

    # The phantom centroid was pruned from the store, so it can't strike again.
    with session_scope(settings) as session:
        aid = session.scalar(select(Account.id))
    reloaded = build_vector_store("topics", aid, settings, dim=embedder.ensure_dim())
    assert reloaded.get(f"{TOPIC_PREFIX}999") is None


# --- (d) per-account refresh reporting -------------------------------------


def _add_second_account(settings) -> tuple[int, int]:
    """Add a 'keep' account with its own copy of the fixtures. Returns (t_id, keep_id)."""
    with session_scope(settings) as session:
        keep = make_account(session, name="keep", config={"directory": str(FIXTURES)})
        sync_account(session, keep, FixtureConnector(FIXTURES), settings)
        t_id = session.scalar(select(Account.id).where(Account.name == "t"))
        return t_id, keep.id


def test_enrich_incremental_reports_per_account(settings):
    embedder = build_embedding_provider(settings)
    llm = _stub_llm()
    _, keep_id = _add_second_account(settings)

    with session_scope(settings) as session:
        report = enrich_incremental(session, settings, embedder, llm)
        assert {a.name for a in report.accounts} == {"t", "keep"}
        # Each account embedded its own messages into its own index.
        assert all(a.embedded > 0 for a in report.accounts)
        assert report.embedded == sum(a.embedded for a in report.accounts)
        assert report.threads_enriched == sum(a.threads_enriched for a in report.accounts)

    # A scoped run touches only the requested account (the others are untouched).
    with session_scope(settings) as session:
        scoped = enrich_incremental(session, settings, embedder, llm, account_ids=[keep_id])
        assert [a.account_id for a in scoped.accounts] == [keep_id]


# --- (e) account removal: full teardown across DB + disk -------------------


def test_delete_account_removes_all_its_data(settings):
    from email_agent.accounts import delete_account
    from email_agent.db.models import (
        Account,
        ActionItem,
        Attachment,
        Participant,
        Person,
        PersonTopicInvolvement,
        StatusCard,
        ThreadTopic,
        Topic,
    )

    embedder = build_embedding_provider(settings)
    llm = _stub_llm()
    target_id, keep_id = _add_second_account(settings)

    # Enrich both so topics/cards/involvement/embeddings exist for each account.
    with session_scope(settings) as session:
        enrich_incremental(session, settings, embedder, llm)

    def scoped_count(session, model, account_id) -> int:
        return session.scalar(
            select(func.count()).select_from(model).where(model.account_id == account_id)
        )

    # Preconditions: the target has rows and on-disk stores.
    vec_dir = settings.account_vector_dir(target_id)
    att_dir = settings.attachments_dir / str(target_id)
    assert (vec_dir / "messages.ids.json").exists()
    assert att_dir.exists()
    with session_scope(settings) as session:
        assert scoped_count(session, Message, target_id) > 0
        assert scoped_count(session, Attachment, target_id) > 0
        keep_msgs = scoped_count(session, Message, keep_id)
        total_participants = session.scalar(select(func.count()).select_from(Participant))
        assert total_participants > 0

    with session_scope(settings) as session:
        assert delete_account(session, target_id, settings) is True

    with session_scope(settings) as session:
        # The account and every account-scoped row of its are gone.
        assert session.get(Account, target_id) is None
        for model in (Message, Thread, Topic, Person, ActionItem, Attachment):
            assert scoped_count(session, model, target_id) == 0
        # The other account is fully intact.
        assert scoped_count(session, Message, keep_id) == keep_msgs
        # Children without account_id were torn down via their parents (no orphans):
        # every remaining participant/threadtopic/card/involvement belongs to 'keep'.
        keep_msg_ids = select(Message.id).where(Message.account_id == keep_id)
        assert session.scalar(select(func.count()).select_from(Participant)) == session.scalar(
            select(func.count()).select_from(Participant).where(
                Participant.message_id.in_(keep_msg_ids)
            )
        )
        keep_topic_ids = select(Topic.id).where(Topic.account_id == keep_id)
        assert session.scalar(select(func.count()).select_from(StatusCard)) == session.scalar(
            select(func.count()).select_from(StatusCard).where(
                StatusCard.topic_id.in_(keep_topic_ids)
            )
        )
        keep_thread_ids = select(Thread.id).where(Thread.account_id == keep_id)
        assert session.scalar(select(func.count()).select_from(ThreadTopic)) == session.scalar(
            select(func.count()).select_from(ThreadTopic).where(
                ThreadTopic.thread_id.in_(keep_thread_ids)
            )
        )
        keep_person_ids = select(Person.id).where(Person.account_id == keep_id)
        assert session.scalar(
            select(func.count()).select_from(PersonTopicInvolvement)
        ) == session.scalar(
            select(func.count()).select_from(PersonTopicInvolvement).where(
                PersonTopicInvolvement.person_id.in_(keep_person_ids)
            )
        )

    # On-disk stores for the target are gone; the survivor's remain.
    assert not vec_dir.exists()
    assert not att_dir.exists()
    assert (settings.account_vector_dir(keep_id) / "messages.ids.json").exists()

    # Idempotent: deleting an already-gone account is a no-op.
    with session_scope(settings) as session:
        assert delete_account(session, target_id, settings) is False


# --- (f) client/project-aware clustering -----------------------------------


def test_bootstrap_partitions_topics_by_client(settings):
    """Two threads about the same kind of work but for different clients (kelly.com vs
    ingenico.com) must land in separate, client-tagged topics — never merged."""
    from email_agent.db.models import Account, Topic
    from email_agent.enrich.topics import bootstrap_topics

    embedder = build_embedding_provider(settings)
    llm = _stub_llm()
    body = "Please run duplicate detection on the customer dataset and report duplicates."
    with session_scope(settings) as session:
        account = session.scalar(select(Account).where(Account.name == "t"))
        for i, (dom, label) in enumerate([("kelly.com", "Kelly"), ("ingenico.com", "Ingenico")]):
            nmsg = NormalizedMessage(
                provider_id=f"dd-{i}",
                message_id=f"dd-{i}@example.com",
                subject=f"Duplicate detection project {label}",  # distinct subject -> distinct thread
                sent_at=datetime(2026, 6, 1),
                sender=Address(email=f"contact@{dom}", name=label),
                to=[Address(email="me@example.com")],
                body_text=body,
            )
            ingest_message(session, account, nmsg, settings)
        aid = account.id

    with session_scope(settings) as session:
        topics = bootstrap_topics(session, embedder, llm, aid, settings)
        by_client: dict[str | None, list[Topic]] = {}
        for t in topics:
            by_client.setdefault(t.client, []).append(t)
        # Both clients exist as their own topics, and they are different topics.
        assert "kelly" in by_client and "ingenico" in by_client
        kelly_ids = {t.id for t in by_client["kelly"]}
        ing_ids = {t.id for t in by_client["ingenico"]}
        assert kelly_ids and ing_ids and kelly_ids.isdisjoint(ing_ids)
        # The client is reflected in the topic name.
        assert any("Kelly" in t.name for t in by_client["kelly"])


def test_classify_thread_gates_by_client(settings):
    """Even when a thread is a near-perfect semantic match for an existing topic, a
    client-key mismatch must prevent the join and create a separate topic."""
    from email_agent.db.models import Account, Topic
    from email_agent.enrich.topics import (
        TOPIC_PREFIX,
        _center,
        _embedding_center,
        _thread_repr,
        classify_thread,
    )
    from email_agent.enrich.vectorstore import build_vector_store

    embedder = build_embedding_provider(settings)
    llm = _stub_llm()
    with session_scope(settings) as session:
        account = session.scalar(select(Account).where(Account.name == "t"))
        ing = ingest_message(
            session,
            account,
            NormalizedMessage(
                provider_id="ing-1",
                message_id="ing-1@example.com",
                subject="Duplicate detection rollout",
                sent_at=datetime(2026, 6, 1),
                sender=Address(email="bob@ingenico.com", name="Bob"),
                to=[Address(email="me@example.com")],
                body_text="Please run duplicate detection.",
            ),
            settings,
        )
        session.flush()
        thread = session.get(Thread, ing.thread_id)
        aid = account.id

        # Seed a Kelly topic whose centroid is EXACTLY the Ingenico thread's vector, so
        # semantic search is guaranteed to return it — the client gate must still apply.
        vec = _center(
            embedder.embed([_thread_repr(session, thread, settings, account)]),
            _embedding_center(settings, aid, embedder),
        )[0]
        kelly = Topic(account_id=aid, name="Dupli Detect — Kelly", client="kelly")
        session.add(kelly)
        session.flush()
        store = build_vector_store("topics", aid, settings, dim=embedder.ensure_dim())
        store.add([f"{TOPIC_PREFIX}{kelly.id}"], vec.reshape(1, -1))
        store.save()

        topic_ids = classify_thread(session, thread, embedder, llm, settings)
        assert kelly.id not in topic_ids                       # did NOT join the Kelly topic
        assert topic_ids                                       # created its own
        assert all(session.get(Topic, t).client == "ingenico" for t in topic_ids)


def test_client_key_none_for_internal_only_thread(settings):
    """A thread with only owner/internal participants has no external client key."""
    from email_agent.db.models import Account
    from email_agent.enrich.client_key import derive_client_key

    with session_scope(settings) as session:
        account = session.scalar(select(Account).where(Account.name == "t"))
        internal = ingest_message(
            session,
            account,
            NormalizedMessage(
                provider_id="int-1",
                message_id="int-1@example.com",
                subject="Internal planning",
                sent_at=datetime(2026, 6, 1),
                sender=Address(email="me@example.com", name="Me"),
                to=[Address(email="me@example.com")],
                body_text="Notes to self.",
            ),
            settings,
        )
        session.flush()
        thread = session.get(Thread, internal.thread_id)
        # Owner is me@example.com (settings fixture); no external/non-freemail domain.
        assert derive_client_key(session, thread, settings, account, llm=None) is None
