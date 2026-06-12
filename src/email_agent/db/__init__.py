"""Database layer: SQLAlchemy models and session/engine helpers."""

from email_agent.db.models import (
    Account,
    ActionItem,
    Attachment,
    Base,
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
from email_agent.db.session import get_engine, init_db, session_scope

__all__ = [
    "Account",
    "ActionItem",
    "Attachment",
    "Base",
    "Digest",
    "EnrichmentState",
    "Message",
    "Participant",
    "Person",
    "PersonTopicInvolvement",
    "StatusCard",
    "Thread",
    "ThreadTopic",
    "Topic",
    "get_engine",
    "init_db",
    "session_scope",
]
