"""Roll up how each person relates to each topic.

Driver  = appears as a sender (FROM) on a topic's messages.
Contributor = a direct recipient (TO) but never a sender.
Peripheral  = only ever cc/bcc (kept in the loop, not directly involved).

This is what powers the "topics I'm directly involved in" vs "only cc'd on" view,
and keeps cc-only noise out of the waiting-on boards.
"""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from email_agent.connectors.base import to_naive_utc
from email_agent.db.models import (
    InvolvementRole,
    Message,
    Participant,
    PersonTopicInvolvement,
    Role,
    ThreadTopic,
    Topic,
)


def _role_from(roles: set[Role]) -> InvolvementRole:
    if Role.FROM in roles:
        return InvolvementRole.DRIVER
    if Role.TO in roles:
        return InvolvementRole.CONTRIBUTOR
    return InvolvementRole.PERIPHERAL


def recompute_involvement(session: Session, account_id: int) -> int:
    """Rebuild PersonTopicInvolvement for one account. Returns the number of rows."""
    topic_ids = select(Topic.id).where(Topic.account_id == account_id)
    session.execute(
        delete(PersonTopicInvolvement).where(PersonTopicInvolvement.topic_id.in_(topic_ids))
    )
    rows = session.execute(
        select(
            ThreadTopic.topic_id,
            Participant.person_id,
            Participant.role,
            Participant.message_id,
            Message.sent_at,
        )
        .join(Message, Message.thread_id == ThreadTopic.thread_id)
        .join(Participant, Participant.message_id == Message.id)
        .where(Message.account_id == account_id)
    ).all()

    agg: dict[tuple[int, int], dict] = {}
    for topic_id, person_id, role, message_id, sent_at in rows:
        a = agg.setdefault((topic_id, person_id), {"roles": set(), "msgs": set(), "last": None})
        a["roles"].add(role)
        a["msgs"].add(message_id)
        s = to_naive_utc(sent_at)
        if s and (a["last"] is None or s > a["last"]):
            a["last"] = s

    for (topic_id, person_id), a in agg.items():
        session.add(
            PersonTopicInvolvement(
                person_id=person_id,
                topic_id=topic_id,
                role=_role_from(a["roles"]),
                message_count=len(a["msgs"]),
                last_activity_at=a["last"],
            )
        )
    return len(agg)
