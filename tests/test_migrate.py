"""Migration tests: a legacy single-user database upgrades in place.

Builds the pre-multi-user schema by hand (no users table; no account_id on
people/threads/topics/attachments/action_items), seeds two accounts' worth of
data, then asserts ``init_db`` rebuilds the tables with ownership backfilled
through ``messages`` and ids preserved.
"""

from __future__ import annotations

import sqlite3

import pytest
from sqlalchemy import select

from email_agent.auth import register_user
from email_agent.config import Settings
from email_agent.db.migrate import LEGACY_USER_EMAIL
from email_agent.db.models import (
    Account,
    ActionItem,
    Attachment,
    Person,
    Thread,
    Topic,
    User,
)
from email_agent.db.session import init_db, reset_engine, session_scope

_LEGACY_DDL = """
CREATE TABLE accounts (id INTEGER PRIMARY KEY, name VARCHAR(255) UNIQUE, kind VARCHAR(32),
    address VARCHAR(320), cursor TEXT, config JSON, created_at DATETIME);
CREATE TABLE people (id INTEGER PRIMARY KEY, email VARCHAR(320) UNIQUE,
    display_name VARCHAR(255), is_owner BOOLEAN, created_at DATETIME);
CREATE TABLE threads (id INTEGER PRIMARY KEY, thread_key VARCHAR(512), subject TEXT,
    subject_norm VARCHAR(512), first_at DATETIME, last_at DATETIME, message_count INTEGER,
    summary TEXT, summary_at DATETIME, created_at DATETIME);
CREATE TABLE messages (id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL,
    provider_id VARCHAR(512), message_id VARCHAR(998), thread_id INTEGER,
    in_reply_to VARCHAR(998), ref_ids JSON, subject TEXT, sent_at DATETIME, body_text TEXT,
    body_html TEXT, snippet TEXT, folder VARCHAR(255), labels JSON, flags JSON,
    raw_headers JSON, enriched_at DATETIME, embedded_at DATETIME, created_at DATETIME);
CREATE TABLE participants (id INTEGER PRIMARY KEY, message_id INTEGER, person_id INTEGER,
    role VARCHAR(8));
CREATE TABLE topics (id INTEGER PRIMARY KEY, name VARCHAR(255), description TEXT,
    status VARCHAR(64), last_activity_at DATETIME, created_at DATETIME);
CREATE TABLE thread_topics (thread_id INTEGER, topic_id INTEGER, weight FLOAT,
    PRIMARY KEY (thread_id, topic_id));
CREATE TABLE attachments (id INTEGER PRIMARY KEY, message_id INTEGER, filename VARCHAR(512),
    mime_type VARCHAR(255), size INTEGER, stored_path TEXT, extracted_text TEXT,
    content_id VARCHAR(255), created_at DATETIME);
CREATE TABLE action_items (id INTEGER PRIMARY KEY, source_message_id INTEGER,
    topic_id INTEGER, person_id INTEGER, description TEXT, direction VARCHAR(16),
    due_date DATETIME, status VARCHAR(8), confidence FLOAT, created_at DATETIME);
CREATE TABLE digests (id INTEGER PRIMARY KEY, kind VARCHAR(16), period_start DATETIME,
    period_end DATETIME, content TEXT, created_at DATETIME);
CREATE TABLE enrichment_state ("key" VARCHAR(128) PRIMARY KEY, value JSON,
    updated_at DATETIME);
"""

_SEED = """
INSERT INTO accounts (id, name, kind, config, created_at)
    VALUES (1, 'one', 'fixture', '{}', '2026-01-01'), (2, 'two', 'imap', '{}', '2026-01-01');
INSERT INTO threads (id, subject, message_count, created_at)
    VALUES (10, 'T1', 1, '2026-01-01'), (20, 'T2', 1, '2026-01-01');
INSERT INTO messages (id, account_id, provider_id, thread_id, subject, created_at)
    VALUES (100, 1, 'p1', 10, 'M1', '2026-01-01'), (200, 2, 'p2', 20, 'M2', '2026-01-01');
INSERT INTO people (id, email, is_owner, created_at)
    VALUES (5, 'alice@x.y', 0, '2026-01-01'), (6, 'bob@x.y', 0, '2026-01-01');
INSERT INTO participants (message_id, person_id, role)
    VALUES (100, 5, 'from'), (200, 6, 'from');
INSERT INTO topics (id, name, status, created_at) VALUES (7, 'Project', 'active', '2026-01-01');
INSERT INTO thread_topics (thread_id, topic_id, weight) VALUES (10, 7, 1.0);
INSERT INTO attachments (id, message_id, filename, mime_type, size, created_at)
    VALUES (3, 100, 'a.txt', 'text/plain', 5, '2026-01-01');
INSERT INTO action_items (id, source_message_id, description, direction, status, confidence, created_at)
    VALUES (4, 200, 'Do it', 'owed_by_me', 'open', 0.5, '2026-01-01');
INSERT INTO enrichment_state ("key", value, updated_at) VALUES ('cluster:last', '{}', '2026-01-01');
"""


@pytest.fixture
def legacy_settings(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path)
    s.ensure_dirs()
    con = sqlite3.connect(str(s.db_path))
    con.executescript(_LEGACY_DDL)
    con.executescript(_SEED)
    con.commit()
    con.close()
    yield s
    reset_engine()


def test_legacy_db_is_upgraded(legacy_settings):
    init_db(legacy_settings)
    with session_scope(legacy_settings) as session:
        # Accounts are parked on the inactive, login-incapable placeholder.
        placeholder = session.scalar(select(User).where(User.email == LEGACY_USER_EMAIL))
        assert placeholder is not None
        assert placeholder.is_active is False and placeholder.password_hash is None
        accounts = list(session.scalars(select(Account).order_by(Account.id)))
        assert [a.user_id for a in accounts] == [placeholder.id] * 2

        # Ownership backfilled through messages; ids preserved.
        assert session.get(Thread, 10).account_id == 1
        assert session.get(Thread, 20).account_id == 2
        alice = session.scalar(select(Person).where(Person.email == "alice@x.y"))
        bob = session.scalar(select(Person).where(Person.email == "bob@x.y"))
        assert (alice.id, alice.account_id) == (5, 1)
        assert (bob.id, bob.account_id) == (6, 2)
        assert session.get(Topic, 7).account_id == 1
        assert session.get(Attachment, 3).account_id == 1
        assert session.get(ActionItem, 4).account_id == 2

    # Idempotent: a second init is a no-op.
    init_db(legacy_settings)


def test_first_registration_claims_upgraded_accounts(legacy_settings):
    init_db(legacy_settings)
    with session_scope(legacy_settings) as session:
        owner = register_user(session, "real-owner@x.y", "long-enough-pw")
        accounts = list(session.scalars(select(Account)))
        assert all(a.user_id == owner.id for a in accounts)
        assert session.scalar(select(User).where(User.email == LEGACY_USER_EMAIL)) is None


def test_topics_client_column_added_and_idempotent(legacy_settings):
    """``ensure_schema`` adds the post-migration ``topics.client`` column, and running
    it again is a harmless no-op."""
    from sqlalchemy import inspect as sa_inspect

    from email_agent.db.session import get_engine

    init_db(legacy_settings)
    engine = get_engine(legacy_settings)
    with engine.connect() as conn:
        cols = {c["name"] for c in sa_inspect(conn).get_columns("topics")}
        assert "client" in cols

    init_db(legacy_settings)  # second run must not raise
    with engine.connect() as conn:
        cols = {c["name"] for c in sa_inspect(conn).get_columns("topics")}
        assert "client" in cols


def test_legacy_vector_store_is_split_per_account(legacy_settings):
    """A flat, pre-multi-user vector index is partitioned into per-account stores.

    The seed has msg 100 in account 1, msg 200 in account 2, and topic 7 in
    account 1, so each vector must land in exactly the owning account's store
    (otherwise search/RAG read empty per-account indexes and return nothing).
    """
    import numpy as np

    from email_agent.enrich.vectorstore import NumpyVectorStore

    s = legacy_settings
    s.ensure_dirs()
    flat_msgs = NumpyVectorStore(path=s.vector_dir / "messages", dim=4)
    flat_msgs.add(["msg:100", "msg:200"], np.eye(4, dtype="float32")[:2])
    flat_msgs.save()
    flat_topics = NumpyVectorStore(path=s.vector_dir / "topics", dim=4)
    flat_topics.add(["topic:7"], np.eye(4, dtype="float32")[2:3])
    flat_topics.save()

    init_db(s)  # ensure_schema (backfills account_id) then migrate_vector_stores

    a1 = NumpyVectorStore(path=s.account_vector_dir(1) / "messages", dim=4)
    a2 = NumpyVectorStore(path=s.account_vector_dir(2) / "messages", dim=4)
    assert a1.get("msg:100") is not None and a1.get("msg:200") is None
    assert a2.get("msg:200") is not None and a2.get("msg:100") is None
    t1 = NumpyVectorStore(path=s.account_vector_dir(1) / "topics", dim=4)
    assert t1.get("topic:7") is not None

    # Originals are renamed aside, so detection — and a second init — is a no-op.
    assert not (s.vector_dir / "messages.ids.json").exists()
    assert (s.vector_dir / "messages.ids.json.migrated").exists()
    init_db(s)
    assert NumpyVectorStore(path=s.account_vector_dir(1) / "messages", dim=4).get("msg:100") is not None
