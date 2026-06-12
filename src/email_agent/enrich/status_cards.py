"""Synthesize a living 'status card' per topic — the headline anti-forgetting view."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from email_agent.db.models import StatusCard, Topic
from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import ThreadSummary
from email_agent.enrich.textutil import render_thread

_SYSTEM = (
    "You produce a status card for a project/topic from its email threads, for someone "
    "who has lost track of it. Give a concise summary, the latest update, the single most "
    "important next action, and any open questions. Base everything strictly on the threads."
)


def synthesize_card(session: Session, topic: Topic, llm: LLMProvider) -> StatusCard:
    blocks = []
    for tt in topic.threads:
        thread = tt.thread
        body = thread.summary or render_thread(session, thread, 2000)
        blocks.append(f"=== Thread: {thread.subject} ===\n{body}")
    text = f"Topic: {topic.name}\n\n" + "\n\n".join(blocks)

    draft = llm.extract(ThreadSummary, _SYSTEM, text[:12000])

    card = topic.card or StatusCard(topic_id=topic.id)
    card.summary = draft.summary
    card.latest_update = draft.latest_update
    card.next_action = draft.next_action
    card.open_questions = list(draft.open_questions or [])
    card.last_synthesized_at = datetime.now(timezone.utc)
    if topic.card is None:
        session.add(card)
    return card
