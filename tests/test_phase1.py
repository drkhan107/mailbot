"""Phase 1 tests: full ingest pipeline over fixtures (threading, people, roles,
attachments, dedup, incremental sync)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, select

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.models import (
    Account,
    Attachment,
    Message,
    Participant,
    Person,
    Role,
    Thread,
)
from email_agent.db.session import reset_engine, session_scope
from email_agent.ingest import sync_account

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path, owner_emails=["me@example.com"])
    from email_agent.db.session import init_db

    init_db(s)
    yield s
    reset_engine()


def _add_fixture_account(session) -> Account:
    from conftest import make_account

    return make_account(session, name="test", config={"directory": str(FIXTURES)})


def test_full_ingest(settings):
    with session_scope(settings) as session:
        account = _add_fixture_account(session)
        stats = sync_account(session, account, FixtureConnector(FIXTURES), settings)
        assert stats.new == 4
        assert stats.skipped == 0

    with session_scope(settings) as session:
        # Two reply chains -> two threads, two messages each.
        threads = list(session.scalars(select(Thread)))
        assert len(threads) == 2
        assert sorted(t.message_count for t in threads) == [2, 2]

        # Five distinct people; the owner is flagged.
        assert session.scalar(select(func.count(Person.id))) == 5
        me = session.scalar(select(Person).where(Person.email == "me@example.com"))
        assert me.is_owner is True


def test_people_span_topics_and_cc_only(settings):
    with session_scope(settings) as session:
        account = _add_fixture_account(session)
        sync_account(session, account, FixtureConnector(FIXTURES), settings)

    with session_scope(settings) as session:
        # Alice is the FROM on messages in BOTH threads (a sender across topics).
        alice = session.scalar(select(Person).where(Person.email == "alice@acme.com"))
        alice_threads = set(
            session.scalars(
                select(Message.thread_id)
                .join(Participant, Participant.message_id == Message.id)
                .where(Participant.person_id == alice.id, Participant.role == Role.FROM)
            )
        )
        assert len(alice_threads) == 2

        # Carol only ever appears as CC (peripheral / cc-only involvement).
        carol = session.scalar(select(Person).where(Person.email == "carol@example.com"))
        carol_roles = set(
            session.scalars(
                select(Participant.role).where(Participant.person_id == carol.id)
            )
        )
        assert carol_roles == {Role.CC}


def test_attachment_stored_and_text_extracted(settings):
    with session_scope(settings) as session:
        account = _add_fixture_account(session)
        sync_account(session, account, FixtureConnector(FIXTURES), settings)

    with session_scope(settings) as session:
        att = session.scalar(select(Attachment))
        assert att is not None
        assert att.filename == "notes.txt"
        assert att.stored_path and Path(att.stored_path).exists()
        assert att.extracted_text and "Migration notes" in att.extracted_text


def test_resync_is_idempotent(settings):
    with session_scope(settings) as session:
        account = _add_fixture_account(session)
        first = sync_account(session, account, FixtureConnector(FIXTURES), settings)
        assert first.new == 4

    with session_scope(settings) as session:
        account = session.scalar(select(Account).where(Account.name == "test"))
        second = sync_account(session, account, FixtureConnector(FIXTURES), settings)
        assert second.new == 0
        assert session.scalar(select(func.count(Message.id))) == 4
