"""SQLAlchemy 2.0 ORM models.

Design note (the core decision): organization is by *content* — thread -> topic.
*People* are a separate, cross-cutting dimension linked to messages with a role
(from/to/cc/bcc). That is what lets one sender appear across many topics, and
lets us distinguish a driver of a topic from someone merely cc'd on it. See
``ThreadTopic`` (many-to-many, weighted) and ``PersonTopicInvolvement``.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# --- Enumerations ----------------------------------------------------------


class Role(str, enum.Enum):
    FROM = "from"
    TO = "to"
    CC = "cc"
    BCC = "bcc"


class InvolvementRole(str, enum.Enum):
    DRIVER = "driver"          # frequent from/to participant
    CONTRIBUTOR = "contributor"
    PERIPHERAL = "peripheral"  # cc/bcc only


class ActionDirection(str, enum.Enum):
    OWED_BY_ME = "owed_by_me"   # I committed to do something
    OWED_TO_ME = "owed_to_me"   # someone owes me
    OTHER = "other"             # commitment between third parties


class ActionStatus(str, enum.Enum):
    OPEN = "open"
    DONE = "done"
    DROPPED = "dropped"


def _enum(e: type[enum.Enum]):
    # Store enum values as VARCHAR (portable, human-readable in SQLite).
    return Enum(e, native_enum=False, values_callable=lambda x: [m.value for m in x])


# --- Tables ----------------------------------------------------------------


class User(Base):
    """A human who signs in to the web app. Owns one or more mail accounts.

    Authentication is by email+password (``password_hash``) and/or external SSO
    (``sso_provider``/``sso_subject``). All data isolation is enforced through the
    accounts a user owns — every domain row is scoped by ``account_id`` and the
    account's ``user_id`` is checked once per request at the boundary.
    """

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("sso_provider", "sso_subject", name="uq_user_sso"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    display_name: Mapped[str | None] = mapped_column(String(255), default=None)
    password_hash: Mapped[str | None] = mapped_column(String(255), default=None)
    sso_provider: Mapped[str | None] = mapped_column(String(32), default=None)  # google | microsoft
    sso_subject: Mapped[str | None] = mapped_column(String(255), default=None)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    accounts: Mapped[list[Account]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Account(Base):
    __tablename__ = "accounts"
    __table_args__ = (
        # One account name and one mailbox address per user (a mailbox is added once).
        UniqueConstraint("user_id", "name", name="uq_account_user_name"),
        UniqueConstraint("user_id", "address", name="uq_account_user_address"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    kind: Mapped[str] = mapped_column(String(32))  # imap | gmail | graph | fixture | outlook
    address: Mapped[str | None] = mapped_column(String(320), default=None)
    cursor: Mapped[str | None] = mapped_column(Text, default=None)  # sync high-water mark
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    # Connection secret (IMAP password / OAuth token JSON), Fernet-encrypted at rest.
    secret_enc: Mapped[bytes | None] = mapped_column(LargeBinary, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    user: Mapped[User] = relationship(back_populates="accounts")
    messages: Mapped[list[Message]] = relationship(back_populates="account")


class Person(Base):
    __tablename__ = "people"
    __table_args__ = (
        # People are per-account now: the same human across two accounts is two rows.
        UniqueConstraint("account_id", "email", name="uq_person_account_email"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    email: Mapped[str] = mapped_column(String(320))
    display_name: Mapped[str | None] = mapped_column(String(255), default=None)
    is_owner: Mapped[bool] = mapped_column(default=False)  # owner address *of this account*
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    participations: Mapped[list[Participant]] = relationship(back_populates="person")


class Thread(Base):
    __tablename__ = "threads"
    __table_args__ = (
        # Threading lookups are always scoped to one account (prevents cross-account
        # merges via shared conversation-id / identical normalized subject).
        Index("ix_thread_account_key", "account_id", "thread_key"),
        Index("ix_thread_account_subjnorm", "account_id", "subject_norm"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    thread_key: Mapped[str | None] = mapped_column(String(512), default=None)
    subject: Mapped[str] = mapped_column(Text, default="")
    subject_norm: Mapped[str | None] = mapped_column(String(512), default=None)
    first_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    last_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[str | None] = mapped_column(Text, default=None)
    summary_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    messages: Mapped[list[Message]] = relationship(
        back_populates="thread", order_by="Message.sent_at"
    )
    topics: Mapped[list[ThreadTopic]] = relationship(back_populates="thread")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("account_id", "provider_id", name="uq_message_account_provider"),
        Index("ix_message_message_id", "message_id"),
        Index("ix_message_thread_id", "thread_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"))
    provider_id: Mapped[str] = mapped_column(String(512))
    message_id: Mapped[str | None] = mapped_column(String(998), default=None)
    thread_id: Mapped[int | None] = mapped_column(ForeignKey("threads.id"), default=None)

    in_reply_to: Mapped[str | None] = mapped_column(String(998), default=None)
    # 'references' is a SQL keyword; store under a safe column name.
    references: Mapped[list[str]] = mapped_column("ref_ids", JSON, default=list)

    subject: Mapped[str] = mapped_column(Text, default="")
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    body_text: Mapped[str] = mapped_column(Text, default="")
    body_html: Mapped[str | None] = mapped_column(Text, default=None)
    snippet: Mapped[str] = mapped_column(Text, default="")
    folder: Mapped[str | None] = mapped_column(String(255), default=None)
    labels: Mapped[list[str]] = mapped_column(JSON, default=list)
    flags: Mapped[list[str]] = mapped_column(JSON, default=list)
    raw_headers: Mapped[dict] = mapped_column(JSON, default=dict)

    enriched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    account: Mapped[Account] = relationship(back_populates="messages")
    thread: Mapped[Thread | None] = relationship(back_populates="messages")
    participants: Mapped[list[Participant]] = relationship(
        back_populates="message", cascade="all, delete-orphan"
    )
    attachments: Mapped[list[Attachment]] = relationship(
        back_populates="message", cascade="all, delete-orphan"
    )


class Participant(Base):
    __tablename__ = "participants"
    __table_args__ = (
        UniqueConstraint("message_id", "person_id", "role", name="uq_participant"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    person_id: Mapped[int] = mapped_column(ForeignKey("people.id"))
    role: Mapped[Role] = mapped_column(_enum(Role))

    message: Mapped[Message] = relationship(back_populates="participants")
    person: Mapped[Person] = relationship(back_populates="participations")


class Attachment(Base):
    __tablename__ = "attachments"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Denormalized account_id: attachment download is the highest IDOR risk, so the
    # ownership check is a single indexed predicate rather than a join through messages.
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    filename: Mapped[str] = mapped_column(String(512), default="")
    mime_type: Mapped[str] = mapped_column(String(255), default="application/octet-stream")
    size: Mapped[int] = mapped_column(Integer, default=0)
    stored_path: Mapped[str | None] = mapped_column(Text, default=None)
    extracted_text: Mapped[str | None] = mapped_column(Text, default=None)
    content_id: Mapped[str | None] = mapped_column(String(255), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    message: Mapped[Message] = relationship(back_populates="attachments")


class Topic(Base):
    __tablename__ = "topics"

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, default=None)
    # Client/organization this topic belongs to (derived key, e.g. "kelly"); None for
    # internal/unknown. Topics are partitioned by this so the *same* project for two
    # clients never merges into one group. See ``enrich.client_key``.
    client: Mapped[str | None] = mapped_column(String(255), default=None, index=True)
    status: Mapped[str] = mapped_column(String(64), default="active")  # active | quiet | closed
    last_activity_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    threads: Mapped[list[ThreadTopic]] = relationship(back_populates="topic")
    card: Mapped[StatusCard | None] = relationship(
        back_populates="topic", uselist=False, cascade="all, delete-orphan"
    )


class ThreadTopic(Base):
    """Many-to-many between threads and topics, with a relevance weight so a
    thread that spans/drifts across subjects can belong to more than one topic."""

    __tablename__ = "thread_topics"

    thread_id: Mapped[int] = mapped_column(ForeignKey("threads.id"), primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), primary_key=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)

    thread: Mapped[Thread] = relationship(back_populates="topics")
    topic: Mapped[Topic] = relationship(back_populates="threads")


class PersonTopicInvolvement(Base):
    """Rolled-up view of how a person relates to a topic: driver vs cc-only, etc."""

    __tablename__ = "person_topic_involvement"

    person_id: Mapped[int] = mapped_column(ForeignKey("people.id"), primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), primary_key=True)
    role: Mapped[InvolvementRole] = mapped_column(
        _enum(InvolvementRole), default=InvolvementRole.PERIPHERAL
    )
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    last_activity_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )


class ActionItem(Base):
    __tablename__ = "action_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Denormalized account_id so the waiting/stale boards filter cheaply.
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    source_message_id: Mapped[int | None] = mapped_column(
        ForeignKey("messages.id"), default=None
    )
    topic_id: Mapped[int | None] = mapped_column(ForeignKey("topics.id"), default=None)
    person_id: Mapped[int | None] = mapped_column(ForeignKey("people.id"), default=None)
    description: Mapped[str] = mapped_column(Text)
    direction: Mapped[ActionDirection] = mapped_column(
        _enum(ActionDirection), default=ActionDirection.OTHER
    )
    due_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    status: Mapped[ActionStatus] = mapped_column(_enum(ActionStatus), default=ActionStatus.OPEN)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class StatusCard(Base):
    __tablename__ = "status_cards"

    id: Mapped[int] = mapped_column(primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), unique=True)
    summary: Mapped[str | None] = mapped_column(Text, default=None)
    latest_update: Mapped[str | None] = mapped_column(Text, default=None)
    next_action: Mapped[str | None] = mapped_column(Text, default=None)
    open_questions: Mapped[list[str]] = mapped_column(JSON, default=list)
    last_synthesized_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=None
    )

    topic: Mapped[Topic] = relationship(back_populates="card")


class Digest(Base):
    __tablename__ = "digests"

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # daily | weekly
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    content: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EnrichmentState(Base):
    """Generic key/value bookkeeping for pipeline stages (e.g. last cluster run).

    Scoped per account: the composite PK ``(account_id, key)`` keeps each account's
    pipeline bookkeeping isolated.
    """

    __tablename__ = "enrichment_state"

    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), primary_key=True)
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
