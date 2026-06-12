"""Daily/weekly digest: what moved, what's waiting on you, what's gone quiet.

Template-based and deterministic (no LLM required), so it always works and is
easy to test. An optional LLM polish pass can be layered on later.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.db.models import ActionDirection, Digest, Message, Topic
from email_agent.features.boards import stale_topics, waiting_board


def _fmt_due(action) -> str:
    return f" (due {action.due_date.date().isoformat()})" if action.due_date else ""


def build_digest(
    session: Session,
    account_id: int,
    settings: Settings | None = None,
    kind: str = "daily",
    now: datetime | None = None,
) -> Digest:
    """One account's digest (each account is a separate brain, so digests are too)."""
    settings = settings or get_settings()
    now = (now or datetime.now(timezone.utc)).replace(tzinfo=None)
    start = now - timedelta(days=7 if kind == "weekly" else 1)

    new_messages = session.scalars(
        select(Message).where(
            Message.account_id == account_id,
            Message.sent_at >= start,
            Message.sent_at <= now,
        )
    ).all()
    active_topics = session.scalars(
        select(Topic)
        .where(Topic.account_id == account_id, Topic.last_activity_at >= start)
        .order_by(Topic.last_activity_at.desc())
    ).all()
    owed_by_me = waiting_board(session, ActionDirection.OWED_BY_ME, account_ids=account_id)
    owed_to_me = waiting_board(session, ActionDirection.OWED_TO_ME, account_ids=account_id)
    stale = stale_topics(session, settings, now, account_ids=account_id)

    lines = [f"# {kind.title()} digest - {start.date()} to {now.date()}", ""]

    lines.append(f"## What moved ({len(new_messages)} new message(s))")
    if active_topics:
        for t in active_topics:
            nxt = f" — next: {t.card.next_action}" if (t.card and t.card.next_action) else ""
            lines.append(f"- **{t.name}**{nxt}")
    else:
        lines.append("- (no active topics in this window)")

    lines.append("")
    lines.append(f"## Waiting on you ({len(owed_by_me)})")
    if owed_by_me:
        lines.extend(f"- {a.description}{_fmt_due(a)}" for a in owed_by_me)
    else:
        lines.append("- Nothing outstanding.")

    lines.append("")
    lines.append(f"## Waiting on others ({len(owed_to_me)})")
    if owed_to_me:
        lines.extend(f"- {a.description}{_fmt_due(a)}" for a in owed_to_me)
    else:
        lines.append("- Nothing outstanding.")

    lines.append("")
    lines.append(f"## Gone quiet ({len(stale)})")
    if stale:
        for t in stale:
            last = t.last_activity_at.date().isoformat() if t.last_activity_at else "never"
            lines.append(f"- **{t.name}** (last activity {last})")
    else:
        lines.append("- Nothing has gone stale.")

    content = "\n".join(lines)
    digest = Digest(
        account_id=account_id, kind=kind, period_start=start, period_end=now, content=content
    )
    session.add(digest)
    return digest
