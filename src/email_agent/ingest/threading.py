"""Group messages into conversation threads.

Resolution order, strongest signal first:
1. Provider conversation id (Gmail threadId / Graph conversationId).
2. RFC-822 reply chain (``In-Reply-To`` / ``References`` -> an existing message).
3. Normalized subject match (best-effort fallback for clients that drop headers).
Otherwise a new thread is created.
"""

from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.connectors.base import NormalizedMessage, to_naive_utc
from email_agent.db.models import Message, Thread

_REPLY_PREFIX = re.compile(r"^\s*((re|fw|fwd|aw|wg)\s*(\[\d+\])?\s*:\s*)+", re.IGNORECASE)
_WS = re.compile(r"\s+")


def normalize_subject(subject: str) -> str:
    s = _REPLY_PREFIX.sub("", subject or "")
    return _WS.sub(" ", s).strip().lower()


def _thread_via_references(
    session: Session, nmsg: NormalizedMessage, account_id: int
) -> Thread | None:
    ref_ids = [r for r in ([nmsg.in_reply_to] + nmsg.references) if r]
    if not ref_ids:
        return None
    parent = session.scalar(
        select(Message).where(
            Message.account_id == account_id,
            Message.message_id.in_(ref_ids),
            Message.thread_id.is_not(None),
        )
    )
    return parent.thread if parent and parent.thread else None


def _thread_via_key(
    session: Session, nmsg: NormalizedMessage, account_id: int
) -> Thread | None:
    if not nmsg.thread_key:
        return None
    return session.scalar(
        select(Thread).where(
            Thread.account_id == account_id, Thread.thread_key == nmsg.thread_key
        )
    )


def _thread_via_subject(
    session: Session, subject_norm: str, account_id: int
) -> Thread | None:
    if not subject_norm:
        return None
    return session.scalar(
        select(Thread).where(
            Thread.account_id == account_id, Thread.subject_norm == subject_norm
        )
    )


def resolve_thread(session: Session, nmsg: NormalizedMessage, account_id: int) -> Thread:
    """Find or create the thread for a message *within one account*.

    All lookups are account-scoped so two accounts (or two users) never get their
    conversations merged via a shared provider conversation-id or an identical
    normalized subject — a cross-tenant leak that cannot be undone after the fact.
    """
    subject_norm = normalize_subject(nmsg.subject)
    thread = (
        _thread_via_references(session, nmsg, account_id)
        or _thread_via_key(session, nmsg, account_id)
        or _thread_via_subject(session, subject_norm, account_id)
    )
    if thread is None:
        thread = Thread(
            account_id=account_id,
            thread_key=nmsg.thread_key,
            subject=nmsg.subject,
            subject_norm=subject_norm or None,
        )
        session.add(thread)
        session.flush()
    elif thread.thread_key is None and nmsg.thread_key:
        thread.thread_key = nmsg.thread_key
    return thread


def update_thread_aggregates(thread: Thread, nmsg: NormalizedMessage) -> None:
    thread.message_count = (thread.message_count or 0) + 1
    sent_at = to_naive_utc(nmsg.sent_at)
    if sent_at is not None:
        first_at = to_naive_utc(thread.first_at)
        last_at = to_naive_utc(thread.last_at)
        if first_at is None or sent_at < first_at:
            thread.first_at = sent_at
        if last_at is None or sent_at > last_at:
            thread.last_at = sent_at
    if not thread.subject and nmsg.subject:
        thread.subject = nmsg.subject
        thread.subject_norm = normalize_subject(nmsg.subject) or None
