"""Phase 0 smoke tests: package imports, DB init, fixture parsing, embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy import inspect

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.session import init_db, reset_engine
from email_agent.enrich.embeddings import HashingEmbeddingProvider
from email_agent.enrich.vectorstore import NumpyVectorStore

FIXTURES = Path(__file__).parent / "fixtures"


def test_init_db_creates_tables(tmp_path):
    reset_engine()
    try:
        engine = init_db(Settings(data_dir=tmp_path))
        names = set(inspect(engine).get_table_names())
        assert {
            "accounts",
            "messages",
            "threads",
            "people",
            "participants",
            "topics",
            "thread_topics",
            "person_topic_involvement",
            "action_items",
            "status_cards",
        } <= names
    finally:
        reset_engine()


def test_fixture_parsing():
    messages = list(FixtureConnector(FIXTURES).fetch())
    assert len(messages) == 4

    kickoff = messages[0]
    assert kickoff.sender is not None
    assert kickoff.sender.email == "alice@acme.com"
    assert "Acme migration" in kickoff.subject
    assert {a.email for a in kickoff.to} == {"me@example.com"}
    assert any(a.email == "bob@example.com" for a in kickoff.cc)

    reply = messages[1]
    assert reply.message_id == "acme-2@example.com"
    assert reply.in_reply_to == "acme-1@acme.com"
    assert "acme-1@acme.com" in reply.references
    assert len(reply.attachments) == 1
    att = reply.attachments[0]
    assert att.filename == "notes.txt"
    assert att.content and b"Migration notes" in att.content


def test_fixture_cursor_is_incremental():
    later = list(FixtureConnector(FIXTURES).fetch(cursor="02_acme_reply.eml"))
    assert [m.provider_id for m in later] == [
        "03_budget_planning.eml",
        "04_budget_followup.eml",
    ]


def test_hashing_embeddings_are_normalized_and_meaningful():
    emb = HashingEmbeddingProvider(dim=128)
    vecs = emb.embed(
        [
            "acme platform migration plan and cutover",
            "acme platform migration plan and cutover",
            "quarterly budget approval and finance numbers",
        ]
    )
    assert vecs.shape == (3, 128)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    # Identical texts are more similar to each other than to the budget text.
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])


def test_numpy_vector_store_roundtrip(tmp_path):
    emb = HashingEmbeddingProvider(dim=64)
    vecs = emb.embed(["alpha", "alpha", "beta gamma"])
    store = NumpyVectorStore(path=tmp_path / "idx", dim=64)
    store.add(["a", "b", "c"], vecs)
    results = store.search(vecs[0], k=2)
    assert {r[0] for r in results} <= {"a", "b"}  # the two identical vectors rank first
    store.save()

    reopened = NumpyVectorStore(path=tmp_path / "idx", dim=64)
    assert len(reopened) == 3
