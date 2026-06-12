"""Phase 3 tests (offline): clustering logic, topic bootstrap wiring, involvement
roll-ups (driver vs cc-only), and status-card synthesis via a stub LLM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.models import (
    Account,
    InvolvementRole,
    Person,
    PersonTopicInvolvement,
    ThreadTopic,
    Topic,
)
from email_agent.db.session import init_db, reset_engine, session_scope
from email_agent.enrich import (
    bootstrap_topics,
    build_embedding_provider,
    recompute_involvement,
    synthesize_card,
)
from email_agent.enrich.cluster import cluster_vectors
from email_agent.enrich.llm import StubLLMProvider
from email_agent.enrich.schemas import ThreadSummary
from email_agent.ingest import sync_account

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path, owner_emails=["me@example.com"])
    init_db(s)
    with session_scope(s) as session:
        from conftest import make_account

        account = make_account(session, config={"directory": str(FIXTURES)})
        sync_account(session, account, FixtureConnector(FIXTURES), s)
    yield s
    reset_engine()


def _normalize(m):
    return (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)


def test_cluster_vectors_separates_groups():
    matrix = _normalize(np.array([[1.0, 0.0], [0.95, 0.05], [0.0, 1.0]], dtype=np.float32))
    groups, centroids = cluster_vectors(["a", "b", "c"], matrix, threshold=0.6)
    assert len(groups) == 2
    by_member = {frozenset(g) for g in groups}
    assert frozenset({"a", "b"}) in by_member
    assert frozenset({"c"}) in by_member
    assert len(centroids) == 2


def test_centering_rescues_clustering_of_cone_embeddings():
    """Regression: modern embeddings (Gemini) sit in a narrow cone, so unrelated
    threads score cosine ~0.9 and a raw threshold collapses everything into one
    topic. Mean-centering (what enrich.topics does) recovers the real groups."""
    from email_agent.enrich.topics import _center

    common = np.array([3.0, 3.0, 0.0, 0.0], dtype=np.float32)  # dominant shared component
    group_a = common + np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0]], dtype=np.float32)
    group_b = common + np.array([[0, 0, 1, 0], [0, 0, 0.9, 0.1]], dtype=np.float32)
    raw = _normalize(np.vstack([group_a, group_b]))
    ids = ["0", "1", "2", "3"]

    # Raw clustering merges all four (every pair is ~0.96 similar).
    raw_groups, _ = cluster_vectors(ids, raw, threshold=0.3)
    assert len(raw_groups) == 1

    # Centering on the mean first separates the two genuine groups.
    centered_groups, _ = cluster_vectors(ids, _center(raw, raw.mean(axis=0)), threshold=0.3)
    assert {frozenset(g) for g in centered_groups} == {frozenset({"0", "1"}), frozenset({"2", "3"})}


def _account_id(session) -> int:
    return session.scalar(select(Account.id))


def test_bootstrap_topics_assigns_all_threads(settings):
    embedder = build_embedding_provider(settings)
    llm = StubLLMProvider()  # topic names fall back to subjects offline
    with session_scope(settings) as session:
        topics = bootstrap_topics(session, embedder, llm, _account_id(session), settings)
        assert len(topics) >= 1

    with session_scope(settings) as session:
        # Every thread is assigned to at least one topic.
        thread_links = session.scalars(select(ThreadTopic.thread_id)).all()
        assert len(set(thread_links)) == 2


def test_involvement_driver_vs_cc_only(settings):
    embedder = build_embedding_provider(settings)
    with session_scope(settings) as session:
        aid = _account_id(session)
        bootstrap_topics(session, embedder, StubLLMProvider(), aid, settings)
        recompute_involvement(session, aid)

    with session_scope(settings) as session:
        alice = session.scalar(select(Person).where(Person.email == "alice@acme.com"))
        carol = session.scalar(select(Person).where(Person.email == "carol@example.com"))

        alice_roles = set(
            session.scalars(
                select(PersonTopicInvolvement.role).where(
                    PersonTopicInvolvement.person_id == alice.id
                )
            )
        )
        carol_roles = set(
            session.scalars(
                select(PersonTopicInvolvement.role).where(
                    PersonTopicInvolvement.person_id == carol.id
                )
            )
        )
        assert alice_roles == {InvolvementRole.DRIVER}      # Alice sends -> drives
        assert carol_roles == {InvolvementRole.PERIPHERAL}  # Carol only cc'd


def test_status_card_synthesis_with_stub(settings):
    def extract_fn(schema, system, user):
        if schema is ThreadSummary:
            return ThreadSummary(
                summary="Card summary.",
                latest_update="Latest thing.",
                next_action="Do the next thing.",
                open_questions=["What about Q?"],
            )
        return schema()

    embedder = build_embedding_provider(settings)
    llm = StubLLMProvider(extract_fn=extract_fn)
    with session_scope(settings) as session:
        bootstrap_topics(session, embedder, StubLLMProvider(), _account_id(session), settings)
        topic = session.scalars(select(Topic)).first()
        synthesize_card(session, topic, llm)
        topic_id = topic.id

    with session_scope(settings) as session:
        topic = session.get(Topic, topic_id)
        assert topic.card is not None
        assert topic.card.summary == "Card summary."
        assert topic.card.next_action == "Do the next thing."
        assert topic.card.open_questions == ["What about Q?"]
