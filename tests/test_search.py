"""Tests for hybrid search (feature A): people resolution + metadata filters + rank."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from email_agent.config import Settings
from email_agent.connectors.fixture import FixtureConnector
from email_agent.db.models import Account
from email_agent.db.session import init_db, reset_engine, session_scope
from email_agent.enrich import build_embedding_provider, build_vector_store, index_messages
from email_agent.enrich.llm import StubLLMProvider
from email_agent.enrich.schemas import SearchQuery
from email_agent.features import hybrid_search_accounts, parse_query, resolve_people
from email_agent.ingest import sync_account

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def populated(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path, owner_emails=["me@example.com"])
    init_db(s)
    with session_scope(s) as session:
        from conftest import make_account

        account = make_account(session, config={"directory": str(FIXTURES)})
        sync_account(session, account, FixtureConnector(FIXTURES), s)
        embedder = build_embedding_provider(s)
        store = build_vector_store("messages", account.id, s, dim=embedder.ensure_dim())
        index_messages(session, embedder, store, account.id)
    yield s
    reset_engine()


def _search(s, q, k=10):
    embedder = build_embedding_provider(s)
    with session_scope(s) as session:
        account_ids = list(session.scalars(select(Account.id)))
        return hybrid_search_accounts(session, q, embedder, account_ids, k=k, settings=s)


def test_resolve_people_by_name(populated):
    with session_scope(populated) as session:
        assert {p.email for p in resolve_people(session, "alice")} == {"alice@acme.com"}
        assert {p.email for p in resolve_people(session, "bob")} == {"bob@example.com"}
        assert resolve_people(session, "nobody") == []


def test_filter_by_sender_name(populated):
    hits = _search(populated, SearchQuery(from_names=["alice"]))
    subjects = {h.message.subject for h in hits}
    # Alice sent the Acme kickoff and the Q3 budget planning mail.
    assert subjects == {"Acme migration kickoff", "Q3 budget planning"}


def test_filter_cc_only_person(populated):
    hits = _search(populated, SearchQuery(cc_names=["carol"]))
    assert len(hits) == 2  # Carol is cc'd on both budget-thread messages


def test_filter_has_attachment(populated):
    hits = _search(populated, SearchQuery(has_attachment=True))
    assert len(hits) == 1
    assert "Re: Acme migration kickoff" == hits[0].message.subject


def test_filter_by_date(populated):
    hits = _search(populated, SearchQuery(date_from="2026-06-03"))
    assert [h.message.subject for h in hits] == ["Re: Q3 budget planning"]


def test_semantic_plus_filter(populated):
    # Among Alice's two emails, the budget one should rank first for a budget query.
    hits = _search(populated, SearchQuery(semantic_text="quarterly budget", from_names=["alice"]))
    assert hits
    assert "budget" in hits[0].message.subject.lower()


def test_parse_query_uses_llm(populated):
    def extract_fn(schema, system, user):
        if schema is SearchQuery:
            return SearchQuery(semantic_text="budget", from_names=["alice"], has_attachment=True)
        return schema()

    q = parse_query(StubLLMProvider(extract_fn=extract_fn), "alice's budget email with attachment")
    assert q.from_names == ["alice"]
    assert q.has_attachment is True
    assert q.semantic_text == "budget"
