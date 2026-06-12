"""Sync orchestration: pull from a connector and persist normalized messages.

Idempotent: re-running a sync skips messages already stored (deduped by
account + provider id, and by Message-ID within the account). Threading, people
resolution, and attachment storage all happen here.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.connectors.base import MailConnector, NormalizedMessage
from email_agent.db.models import Account, Message, Participant
from email_agent.ingest.attachments import store_attachment
from email_agent.ingest.people import resolve_person
from email_agent.ingest.threading import resolve_thread, update_thread_aggregates


@dataclass
class SyncStats:
    new: int = 0
    skipped: int = 0
    cursor: str | None = None


def _already_stored(session: Session, account_id: int, nmsg: NormalizedMessage) -> bool:
    if session.scalar(
        select(Message.id).where(
            Message.account_id == account_id, Message.provider_id == nmsg.provider_id
        )
    ):
        return True
    if nmsg.message_id and session.scalar(
        select(Message.id).where(
            Message.account_id == account_id, Message.message_id == nmsg.message_id
        )
    ):
        return True
    return False


def _owner_emails_for(account: Account, settings: Settings) -> set[str]:
    """Addresses treated as 'me' for this account: the mailbox address plus any
    globally configured owner aliases."""
    owners = {e.strip().lower() for e in settings.owner_emails if e.strip()}
    if account.address:
        owners.add(account.address.strip().lower())
    return owners


def ingest_message(
    session: Session,
    account: Account,
    nmsg: NormalizedMessage,
    settings: Settings | None = None,
) -> Message | None:
    """Store one normalized message. Returns the Message, or None if it was a dup."""
    settings = settings or get_settings()
    if _already_stored(session, account.id, nmsg):
        return None

    thread = resolve_thread(session, nmsg, account.id)
    owner_emails = _owner_emails_for(account, settings)

    message = Message(
        account_id=account.id,
        provider_id=nmsg.provider_id,
        message_id=nmsg.message_id,
        thread_id=thread.id,
        in_reply_to=nmsg.in_reply_to,
        references=list(nmsg.references),
        subject=nmsg.subject,
        sent_at=nmsg.sent_at,
        body_text=nmsg.body_text,
        body_html=nmsg.body_html,
        snippet=nmsg.snippet,
        folder=nmsg.folder,
        labels=list(nmsg.labels),
        flags=list(nmsg.flags),
        raw_headers=dict(nmsg.raw_headers),
    )
    session.add(message)
    session.flush()

    seen: set[tuple[int, str]] = set()
    for address, role in nmsg.participants():
        person = resolve_person(session, address, account.id, owner_emails)
        key = (person.id, role.value)
        if key in seen:
            continue
        seen.add(key)
        session.add(Participant(message_id=message.id, person_id=person.id, role=role))

    for raw in nmsg.attachments:
        attachment = store_attachment(settings, account.id, nmsg.provider_id, raw)
        attachment.account_id = account.id
        attachment.message_id = message.id
        session.add(attachment)

    update_thread_aggregates(thread, nmsg)
    return message


def sync_account(
    session: Session,
    account: Account,
    connector: MailConnector,
    settings: Settings | None = None,
    limit: int | None = None,
) -> SyncStats:
    settings = settings or get_settings()
    stats = SyncStats(cursor=account.cursor)
    count = 0
    for nmsg in connector.fetch(account.cursor):
        message = ingest_message(session, account, nmsg, settings)
        if message is None:
            stats.skipped += 1
        else:
            stats.new += 1
        cursor = connector.cursor_for(nmsg)
        if cursor and (stats.cursor is None or cursor > stats.cursor):
            stats.cursor = cursor
        count += 1
        if limit is not None and count >= limit:
            break

    # A provider-managed cursor (IMAP UID, Gmail historyId) wins over cursor_for.
    final = connector.final_cursor()
    if final is not None:
        stats.cursor = final

    account.cursor = stats.cursor
    session.flush()
    return stats
