"""Render a thread (and helpers) into plain text for the LLM and embeddings."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.db.models import Message, Participant, Person, Role, Thread


def message_sender(session: Session, message: Message) -> str:
    email = session.scalar(
        select(Person.email)
        .join(Participant, Participant.person_id == Person.id)
        .where(Participant.message_id == message.id, Participant.role == Role.FROM)
    )
    return email or "unknown"


def render_message(session: Session, message: Message, body_limit: int = 4000) -> str:
    sender = message_sender(session, message)
    when = message.sent_at.isoformat() if message.sent_at else "?"
    body = (message.body_text or message.snippet or "").strip()[:body_limit]
    parts = [f"--- From: {sender} | {when} ---", body]
    for att in message.attachments:
        if att.extracted_text:
            parts.append(f"[Attachment {att.filename}]: {att.extracted_text[:500]}")
    return "\n".join(parts)


def render_thread(session: Session, thread: Thread, max_chars: int = 8000) -> str:
    lines = [f"Subject: {thread.subject}"]
    for message in thread.messages:  # relationship is ordered by sent_at
        lines.append("")
        lines.append(render_message(session, message))
    return "\n".join(lines)[:max_chars]
