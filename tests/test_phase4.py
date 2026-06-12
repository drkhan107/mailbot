"""Phase 4 tests (offline): waiting-on boards, stale radar, action->topic linking,
RAG chat (stub LLM + hashing retrieval), and digest generation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.models import (
    Account,
    ActionDirection,
    ActionItem,
    ActionStatus,
    Digest,
    Message,
    Topic,
)
from email_agent.db.session import init_db, reset_engine, session_scope
from email_agent.enrich import (
    bootstrap_topics,
    build_embedding_provider,
    build_vector_store,
    index_messages,
    link_action_items_to_topics,
)
from email_agent.enrich.llm import StubLLMProvider
from email_agent.features import answer_question, build_digest, stale_topics, waiting_board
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


def _account_id(session) -> int:
    return session.scalar(select(Account.id))


def test_waiting_board_filters_and_orders(settings):
    with session_scope(settings) as session:
        aid = _account_id(session)
        session.add_all(
            [
                ActionItem(account_id=aid, description="A soon",
                           direction=ActionDirection.OWED_BY_ME,
                           due_date=datetime(2026, 6, 5)),
                ActionItem(account_id=aid, description="B later",
                           direction=ActionDirection.OWED_BY_ME,
                           due_date=datetime(2026, 6, 20)),
                ActionItem(account_id=aid, description="C done",
                           direction=ActionDirection.OWED_BY_ME,
                           status=ActionStatus.DONE),
                ActionItem(account_id=aid, description="D theirs",
                           direction=ActionDirection.OWED_TO_ME),
            ]
        )

    with session_scope(settings) as session:
        mine = waiting_board(session, ActionDirection.OWED_BY_ME)
        assert [a.description for a in mine] == ["A soon", "B later"]  # open only, due asc
        theirs = waiting_board(session, ActionDirection.OWED_TO_ME)
        assert [a.description for a in theirs] == ["D theirs"]


def test_stale_topics(settings):
    now = datetime(2026, 6, 20)
    with session_scope(settings) as session:
        aid = _account_id(session)
        session.add_all(
            [
                Topic(account_id=aid, name="Fresh", last_activity_at=now - timedelta(days=1)),
                Topic(account_id=aid, name="Quiet", last_activity_at=now - timedelta(days=14)),
            ]
        )

    with session_scope(settings) as session:
        stale = stale_topics(session, settings, now=now)
        assert [t.name for t in stale] == ["Quiet"]


def test_link_action_items_to_topics(settings):
    embedder = build_embedding_provider(settings)
    with session_scope(settings) as session:
        aid = _account_id(session)
        bootstrap_topics(session, embedder, StubLLMProvider(), aid, settings)
        acme_msg = session.scalar(
            select(Message).where(Message.subject.like("%migration%"))
        )
        session.add(
            ActionItem(account_id=aid, description="Do migration thing",
                       source_message_id=acme_msg.id)
        )

    with session_scope(settings) as session:
        linked = link_action_items_to_topics(session, _account_id(session))
        assert linked == 1
        action = session.scalar(select(ActionItem))
        assert action.topic_id is not None
        topic = session.get(Topic, action.topic_id)
        assert "migration" in topic.name.lower() or "acme" in topic.name.lower()


def test_chat_answers_with_citation(settings):
    embedder = build_embedding_provider(settings)
    with session_scope(settings) as session:
        aid = _account_id(session)
        store = build_vector_store("messages", aid, settings, dim=embedder.ensure_dim())
        index_messages(session, embedder, store, aid)

    store = build_vector_store("messages", aid, settings, dim=embedder.ensure_dim())
    llm = StubLLMProvider(complete_fn=lambda system, user: "The budget needs approval by Tuesday [1].")
    with session_scope(settings) as session:
        result = answer_question(session, "when is the budget due?", embedder, store, llm, k=3)
        assert "[1]" in result.answer
        assert result.sources
        assert "budget" in (result.sources[0].subject or "").lower()


def test_digest_build_and_persist(settings):
    now = datetime(2026, 6, 3, 18, 0, 0)
    with session_scope(settings) as session:
        aid = _account_id(session)
        session.add(Topic(account_id=aid, name="Acme Migration",
                          last_activity_at=now - timedelta(hours=2)))
        session.add(
            ActionItem(account_id=aid, description="Approve the budget",
                       direction=ActionDirection.OWED_BY_ME)
        )

    with session_scope(settings) as session:
        d = build_digest(session, _account_id(session), settings, kind="daily", now=now)
        content = d.content

    assert "Waiting on you" in content
    assert "Approve the budget" in content
    assert "Acme Migration" in content
    with session_scope(settings) as session:
        assert session.scalar(select(Digest)) is not None
