"""End-to-end pipeline orchestration for steady-state operation.

``refresh`` is the one-shot "keep everything current" entry point used by both the
CLI and the scheduler: pull new mail, embed it, (re)enrich threads that changed,
classify new threads into topics, recompute involvement, and refresh the status
cards of any topics that were touched.

Unlike ``organize`` (which re-clusters all topics from scratch), refresh is
incremental — existing topics are preserved and only new/changed threads move.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.connectors import connector_from_account
from email_agent.connectors.base import to_naive_utc
from email_agent.db.models import Account, ActionItem, Message, Thread, ThreadTopic, Topic
from email_agent.db.scope import AccountIds
from email_agent.db.session import session_scope
from email_agent.enrich import (
    build_embedding_provider,
    build_llm_provider,
    build_vector_store,
    classify_thread,
    extract_thread_actions,
    index_messages,
    link_action_items_to_topics,
    recompute_involvement,
    summarize_thread,
)
from email_agent.enrich.status_cards import synthesize_card
from email_agent.ingest import sync_account


@dataclass
class AccountRefresh:
    """What changed for one account in a single refresh run."""

    account_id: int
    name: str
    new_messages: int = 0      # newly fetched from the connector this run
    embedded: int = 0          # newly embedded into this account's vector index
    threads_enriched: int = 0  # threads (re)summarized / classified this run


@dataclass
class RefreshReport:
    """A refresh's outcome, broken down per account.

    The top-level totals (``new_messages``/``embedded``/``threads_enriched``) are
    derived from the per-account rows so existing callers keep working while the
    UI/CLI can also show the per-account breakdown the dashboard now wants.
    """

    accounts: list[AccountRefresh] = field(default_factory=list)
    cards_refreshed: int = 0

    @property
    def new_messages(self) -> int:
        return sum(a.new_messages for a in self.accounts)

    @property
    def embedded(self) -> int:
        return sum(a.embedded for a in self.accounts)

    @property
    def threads_enriched(self) -> int:
        return sum(a.threads_enriched for a in self.accounts)


def _scoped_accounts(session: Session, account_ids: AccountIds | None) -> list[Account]:
    """Accounts to operate on: a specific user's, or all of them when unscoped.

    ``Account``'s own scope column is ``id`` (not ``account_id``), so it is filtered
    directly rather than through ``db.scope.account_filter``.
    """
    query = select(Account)
    if account_ids is not None:
        ids = [account_ids] if isinstance(account_ids, int) else list(account_ids)
        query = query.where(Account.id.in_(ids))
    return list(session.scalars(query.order_by(Account.name)))


def threads_needing_enrichment(session: Session, account_id: int | None = None) -> list[Thread]:
    """Threads never summarized, or with new activity since their last summary."""
    query = select(Thread)
    if account_id is not None:
        query = query.where(Thread.account_id == account_id)
    out: list[Thread] = []
    for thread in session.scalars(query):
        summarized = to_naive_utc(thread.summary_at)
        last = to_naive_utc(thread.last_at)
        if summarized is None or (last is not None and last > summarized):
            out.append(thread)
    return out


def clear_thread_actions(session: Session, thread: Thread) -> None:
    msg_ids = select(Message.id).where(Message.thread_id == thread.id)
    session.execute(delete(ActionItem).where(ActionItem.source_message_id.in_(msg_ids)))


def sync_all(
    session: Session, settings: Settings, account_ids: AccountIds | None = None
) -> dict[int, int]:
    """Pull new mail for the given accounts (default: all). Returns id -> new count."""
    counts: dict[int, int] = {}
    for account in _scoped_accounts(session, account_ids):
        connector = connector_from_account(account, settings)
        stats = sync_account(session, account, connector, settings)
        counts[account.id] = stats.new
    return counts


def enrich_incremental(
    session: Session,
    settings: Settings,
    embedder,
    llm,
    account_ids: AccountIds | None = None,
) -> RefreshReport:
    """Per account (each has its own vector index): embed, re-enrich, roll up.

    Builds one ``AccountRefresh`` row per account (even when nothing changed), so
    the report always reflects every account the run touched.
    """
    report = RefreshReport()

    for account in _scoped_accounts(session, account_ids):
        account_id = account.id
        row = AccountRefresh(account_id=account_id, name=account.name)

        # 1. Embed any new messages into this account's index.
        store = build_vector_store("messages", account_id, settings, dim=embedder.ensure_dim())
        row.embedded = index_messages(session, embedder, store, account_id)

        # 2. (Re)enrich threads that are new or have changed since last summary.
        touched_topics: set[int] = set()
        for thread in threads_needing_enrichment(session, account_id):
            summarize_thread(session, thread, llm)
            clear_thread_actions(session, thread)
            extract_thread_actions(session, thread, llm, settings)
            # Only classify threads not yet assigned to any topic (query, not the
            # possibly-stale relationship cache).
            assigned = session.scalar(
                select(func.count())
                .select_from(ThreadTopic)
                .where(ThreadTopic.thread_id == thread.id)
            )
            if not assigned:
                classify_thread(session, thread, embedder, llm, settings)
            session.flush()
            topic_ids = session.scalars(
                select(ThreadTopic.topic_id).where(ThreadTopic.thread_id == thread.id)
            ).all()
            touched_topics.update(topic_ids)
            row.threads_enriched += 1

        # 3. Recompute roll-ups and link action items to their topics.
        recompute_involvement(session, account_id)
        link_action_items_to_topics(session, account_id)

        # 4. Refresh the status cards of touched topics.
        for topic_id in touched_topics:
            topic = session.get(Topic, topic_id)
            if topic is not None:
                synthesize_card(session, topic, llm)
                report.cards_refreshed += 1

        report.accounts.append(row)

    return report


def refresh(
    settings: Settings | None = None, account_ids: AccountIds | None = None
) -> RefreshReport:
    """Full steady-state refresh: sync -> embed -> re-enrich -> classify -> cards.

    Pass ``account_ids`` to limit the run to one user's accounts (the web dashboard
    does this); leave it unset to refresh every account (CLI / scheduler).
    """
    settings = settings or get_settings()
    embedder = build_embedding_provider(settings)
    llm = build_llm_provider(settings, role="chat")
    with session_scope(settings) as session:
        synced = sync_all(session, settings, account_ids)
        report = enrich_incremental(session, settings, embedder, llm, account_ids)
        for row in report.accounts:
            row.new_messages = synced.get(row.account_id, 0)
    return report
