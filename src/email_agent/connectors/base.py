"""The provider-neutral connector interface.

Every mail source (IMAP/POP, Gmail, Microsoft Graph, or a test fixture) implements
``MailConnector`` and yields ``NormalizedMessage`` objects. Nothing downstream of
the connector layer knows which provider a message came from.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone

from email_agent.db.models import Role


def to_naive_utc(dt: datetime | None) -> datetime | None:
    """Normalize any datetime to naive UTC.

    SQLite drops tzinfo on read, so we standardize on naive UTC everywhere to
    avoid aware/naive comparison errors. Naive inputs are assumed to be UTC.
    """
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


@dataclass(frozen=True)
class Address:
    email: str
    name: str | None = None

    @property
    def normalized(self) -> str:
        return self.email.strip().lower()


@dataclass
class RawAttachment:
    filename: str
    mime_type: str = "application/octet-stream"
    size: int = 0
    content: bytes | None = None
    content_id: str | None = None


@dataclass
class NormalizedMessage:
    """A single email, normalized across providers."""

    provider_id: str                       # connector-local id (IMAP UID, Gmail id, ...)
    message_id: str | None = None          # RFC-822 Message-ID (dedup + threading)
    in_reply_to: str | None = None
    references: list[str] = field(default_factory=list)
    thread_key: str | None = None          # provider conversation/thread id, if any
    subject: str = ""
    sent_at: datetime | None = None
    sender: Address | None = None
    to: list[Address] = field(default_factory=list)
    cc: list[Address] = field(default_factory=list)
    bcc: list[Address] = field(default_factory=list)
    body_text: str = ""
    body_html: str | None = None
    snippet: str = ""
    folder: str | None = None
    labels: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    attachments: list[RawAttachment] = field(default_factory=list)
    raw_headers: dict[str, str] = field(default_factory=dict)

    def participants(self) -> list[tuple[Address, Role]]:
        out: list[tuple[Address, Role]] = []
        if self.sender:
            out.append((self.sender, Role.FROM))
        out.extend((a, Role.TO) for a in self.to)
        out.extend((a, Role.CC) for a in self.cc)
        out.extend((a, Role.BCC) for a in self.bcc)
        return out


class MailConnector(ABC):
    """Base class for all mail sources.

    Implementations stream normalized messages and define how a sync cursor is
    derived so the ingest layer can persist a high-water mark and fetch only new
    or changed mail on the next run.
    """

    #: short stable identifier persisted on the Account row (imap/gmail/graph/fixture)
    kind: str = "base"

    @abstractmethod
    def fetch(self, cursor: str | None = None) -> Iterator[NormalizedMessage]:
        """Yield messages newer than ``cursor`` (or all messages if ``None``)."""

    def cursor_for(self, message: NormalizedMessage) -> str | None:
        """Cursor value representing 'up to and including this message'.

        The ingest layer keeps the lexicographic maximum across a run. Use this
        only when message ids sort correctly (e.g. the fixture connector).
        Providers with non-sortable ids or opaque tokens should implement
        ``final_cursor`` instead.
        """
        return None

    def final_cursor(self) -> str | None:
        """The cursor to persist after a completed ``fetch`` run.

        Preferred over ``cursor_for`` when the provider owns its own delta token
        (Gmail historyId, Graph delta link) or needs structured cursors
        (IMAP ``UIDVALIDITY:UID``). Return ``None`` to fall back to ``cursor_for``.
        """
        return None
