"""Thread summarization via the LLM provider."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from email_agent.db.models import Thread
from email_agent.enrich.llm import LLMProvider
from email_agent.enrich.schemas import ThreadSummary
from email_agent.enrich.textutil import render_thread

_SYSTEM = (
    "You summarize an email thread for a busy person who has lost track of it. "
    "Be concrete and factual. Capture what the thread is about, the latest development, "
    "the single most important next step, and any unresolved open questions. "
    "Do not invent details that are not in the thread."
)


def summarize_thread(session: Session, thread: Thread, llm: LLMProvider) -> ThreadSummary:
    text = render_thread(session, thread)
    result = llm.extract(ThreadSummary, _SYSTEM, text)
    thread.summary = result.summary
    thread.summary_at = datetime.now(timezone.utc)
    return result
