"""Phase 2 tests (offline): summarization + owner-aware action extraction via a
stub LLM, and embed/index/search via the hashing embedder + NumPy store."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.models import ActionDirection, ActionItem, Person, Thread
from email_agent.db.session import init_db, reset_engine, session_scope
from email_agent.enrich import (
    build_embedding_provider,
    build_vector_store,
    extract_thread_actions,
    index_messages,
    summarize_thread,
)
from email_agent.enrich.llm import StubLLMProvider
from email_agent.enrich.schemas import ActionItemDraft, ActionItemList, ThreadSummary
from email_agent.features import semantic_search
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


def _scripted_extract(schema, system, user):
    if schema is ThreadSummary:
        return ThreadSummary(summary="Summary of the thread.", next_action="Follow up.")
    if schema is ActionItemList:
        items = []
        low = user.lower()
        if "migration plan" in low:
            items.append(
                ActionItemDraft(description="Send migration plan", owner_email="alice@acme.com")
            )
        if "approve the q3 budget" in low:
            items.append(
                ActionItemDraft(description="Approve Q3 budget", owner_email="me@example.com")
            )
        return ActionItemList(items=items)
    return schema()


def _thread_by_subject(session, fragment: str) -> Thread:
    return session.scalars(
        select(Thread).where(Thread.subject_norm.like(f"%{fragment}%"))
    ).first()


def test_summarize_sets_thread_summary(settings):
    llm = StubLLMProvider(extract_fn=_scripted_extract)
    with session_scope(settings) as session:
        thread = _thread_by_subject(session, "acme migration")
        summarize_thread(session, thread, llm)
    with session_scope(settings) as session:
        thread = _thread_by_subject(session, "acme migration")
        assert thread.summary == "Summary of the thread."
        assert thread.summary_at is not None


def test_action_direction_is_owner_aware(settings):
    llm = StubLLMProvider(extract_fn=_scripted_extract)
    with session_scope(settings) as session:
        acme = _thread_by_subject(session, "acme migration")
        budget = _thread_by_subject(session, "budget")
        extract_thread_actions(session, acme, llm, settings)
        extract_thread_actions(session, budget, llm, settings)

    with session_scope(settings) as session:
        alice = session.scalar(select(Person).where(Person.email == "alice@acme.com"))
        me = session.scalar(select(Person).where(Person.email == "me@example.com"))
        actions = {a.description: a for a in session.scalars(select(ActionItem))}

        # Alice owes the owner -> owed_to_me; the owner owes Dave -> owed_by_me.
        assert actions["Send migration plan"].direction == ActionDirection.OWED_TO_ME
        assert actions["Send migration plan"].person_id == alice.id
        assert actions["Approve Q3 budget"].direction == ActionDirection.OWED_BY_ME
        assert actions["Approve Q3 budget"].person_id == me.id


def test_index_and_semantic_search(settings):
    from email_agent.db.models import Account

    embedder = build_embedding_provider(settings)  # hashing (offline)
    with session_scope(settings) as session:
        aid = session.scalar(select(Account.id))
        store = build_vector_store("messages", aid, settings, dim=embedder.dim)
        count = index_messages(session, embedder, store, aid)
        assert count == 4

    store = build_vector_store("messages", aid, settings, dim=embedder.dim)  # reload from disk
    with session_scope(settings) as session:
        hits = semantic_search(session, "approve the quarterly budget", embedder, store, k=2)
        assert hits
        assert "budget" in (hits[0].message.subject or "").lower()
