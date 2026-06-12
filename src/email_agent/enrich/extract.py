"""Extract action items / commitments from a thread.

Direction (owed_by_me vs owed_to_me) is resolved against the configured owner
addresses, not just trusted from the model: if the responsible person is the
owner it's owed_by_me; if it's someone else it's owed_to_me.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.config import Settings, get_settings
from email_agent.connectors.base import to_naive_utc
from email_agent.db.models import ActionDirection, ActionItem, Message, Person, Thread, ThreadTopic
from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import ActionItemDraft, ActionItemList
from email_agent.enrich.textutil import render_thread

_SYSTEM = (
    "Extract concrete action items and commitments from this email thread. "
    "An action item is a specific task someone agreed to do or was asked to do "
    "(e.g. 'send the migration plan by Friday', 'approve the budget'). "
    "For each, set owner_email to the person responsible when identifiable, a due_date "
    "in ISO format if stated, and your confidence. Ignore vague intentions and pleasantries."
)


def _resolve_direction(
    session: Session, draft: ActionItemDraft, settings: Settings, account_id: int
) -> ActionDirection:
    if draft.owner_email:
        email = draft.owner_email.strip().lower()
        # Owner = configured owner_emails OR a Person flagged is_owner *in this account*
        # (set at ingest from the account's own mailbox address).
        if settings.owns(email):
            return ActionDirection.OWED_BY_ME
        person = session.scalar(
            select(Person).where(Person.account_id == account_id, Person.email == email)
        )
        if person and person.is_owner:
            return ActionDirection.OWED_BY_ME
        return ActionDirection.OWED_TO_ME
    try:
        return ActionDirection(draft.direction)
    except ValueError:
        return ActionDirection.OTHER


def _parse_due(value: str | None):
    if not value:
        return None
    try:
        from dateutil import parser as dateparser

        return to_naive_utc(dateparser.parse(value))
    except (ValueError, OverflowError, TypeError):
        return None


def extract_thread_actions(
    session: Session,
    thread: Thread,
    llm: LLMProvider,
    settings: Settings | None = None,
) -> list[ActionItem]:
    settings = settings or get_settings()
    account_id = thread.account_id
    text = render_thread(session, thread)
    drafts = llm.extract(ActionItemList, _SYSTEM, text).items

    last_message = thread.messages[-1] if thread.messages else None
    created: list[ActionItem] = []
    for draft in drafts:
        person = None
        if draft.owner_email:
            person = session.scalar(
                select(Person).where(
                    Person.account_id == account_id,
                    Person.email == draft.owner_email.strip().lower(),
                )
            )
        action = ActionItem(
            account_id=account_id,
            source_message_id=last_message.id if last_message else None,
            person_id=person.id if person else None,
            description=draft.description,
            direction=_resolve_direction(session, draft, settings, account_id),
            due_date=_parse_due(draft.due_date),
            confidence=draft.confidence,
        )
        session.add(action)
        created.append(action)
    return created


def link_action_items_to_topics(session: Session, account_id: int) -> int:
    """Attach each action item to its source message's primary topic.

    Action items are extracted before topics exist, so this runs after organize
    to connect the waiting-on boards to projects. Returns the number linked.
    """
    linked = 0
    actions = session.scalars(
        select(ActionItem).where(
            ActionItem.account_id == account_id, ActionItem.source_message_id.is_not(None)
        )
    ).all()
    for action in actions:
        message = session.get(Message, action.source_message_id)
        if message is None or message.thread_id is None:
            continue
        tt = session.scalar(
            select(ThreadTopic)
            .where(ThreadTopic.thread_id == message.thread_id)
            .order_by(ThreadTopic.weight.desc())
        )
        if tt is not None:
            action.topic_id = tt.topic_id
            linked += 1
    return linked
