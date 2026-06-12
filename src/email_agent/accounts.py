"""Account lifecycle that spans the database *and* on-disk artifacts.

Adding an account is a single INSERT (done inline by the web route / CLI), but
*removing* one has to tear down everything derived from it: every per-account row
across the schema, the join/derived rows that hang off those, and the two on-disk
stores keyed by account id — the vector index (``data/vectors/<id>/``) and the
attachment blobs (``data/attachments/<id>/``).

Foreign keys are enforced (``PRAGMA foreign_keys=ON``), so rows are deleted
children-first. Bulk deletes use ``synchronize_session=False``: this is a teardown,
so there is no in-memory state worth keeping in sync.
"""

from __future__ import annotations

import shutil

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.connectors import forget_account_secret
from email_agent.db.models import (
    Account,
    ActionItem,
    Attachment,
    Digest,
    EnrichmentState,
    Message,
    Participant,
    Person,
    PersonTopicInvolvement,
    StatusCard,
    Thread,
    ThreadTopic,
    Topic,
)


def delete_account(session: Session, account_id: int, settings: Settings | None = None) -> bool:
    """Permanently delete an account and everything derived from it.

    Returns ``False`` if no such account exists (so callers can 404), ``True`` once
    it and all its data are gone. Idempotent — a second call is a no-op. The caller's
    ``session_scope`` commit makes the row deletes durable; the on-disk stores are
    removed here (a partial failure leaves orphaned files, never orphaned rows).
    """
    settings = settings or get_settings()
    account = session.get(Account, account_id)
    if account is None:
        return False

    # Id sets for the children that don't themselves carry account_id.
    msg_ids = select(Message.id).where(Message.account_id == account_id)
    thread_ids = select(Thread.id).where(Thread.account_id == account_id)
    topic_ids = select(Topic.id).where(Topic.account_id == account_id)
    person_ids = select(Person.id).where(Person.account_id == account_id)

    # Bulk teardown: no in-memory state worth keeping in sync.
    opts = {"execution_options": {"synchronize_session": False}}
    # 1. Rows that reference messages/threads/topics/people — deleted first.
    session.execute(delete(Participant).where(Participant.message_id.in_(msg_ids)), **opts)
    session.execute(delete(Attachment).where(Attachment.account_id == account_id), **opts)
    session.execute(delete(StatusCard).where(StatusCard.topic_id.in_(topic_ids)), **opts)
    session.execute(delete(ThreadTopic).where(ThreadTopic.thread_id.in_(thread_ids)), **opts)
    session.execute(
        delete(PersonTopicInvolvement).where(PersonTopicInvolvement.person_id.in_(person_ids)),
        **opts,
    )
    session.execute(delete(ActionItem).where(ActionItem.account_id == account_id), **opts)

    # 2. The account-scoped parents.
    session.execute(delete(Message).where(Message.account_id == account_id), **opts)
    session.execute(delete(Thread).where(Thread.account_id == account_id), **opts)
    session.execute(delete(Topic).where(Topic.account_id == account_id), **opts)
    session.execute(delete(Person).where(Person.account_id == account_id), **opts)
    session.execute(delete(Digest).where(Digest.account_id == account_id), **opts)
    session.execute(delete(EnrichmentState).where(EnrichmentState.account_id == account_id), **opts)

    forget_account_secret(account)  # best-effort: clear any legacy keyring entry
    session.delete(account)
    session.flush()

    # 3. On-disk stores keyed by account id (vector index + attachment blobs).
    for path in (
        settings.account_vector_dir(account_id),
        settings.attachments_dir / str(account_id),
    ):
        shutil.rmtree(path, ignore_errors=True)
    return True
