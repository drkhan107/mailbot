"""Derive a thread's *client / organization key* — the basis for grouping topics.

Topic clustering is otherwise purely content-based, so the same kind of work for two
different clients (a "duplicate detection" project for Kelly vs Ingenico) embeds almost
identically and merges into one topic. The reliable distinguishing signal is *who is on
the email*: the external participant domain (``@kelly.com`` vs ``@ingenico.com``), or —
when there is no meaningful external domain — a client name read from the text.

``derive_client_key`` returns a short, normalized key (``"kelly"``) used to *partition*
clustering: two threads can only land in the same topic when their keys match. ``None``
is a legitimate key for internal / no-client threads (they group among themselves).
"""

from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.config import Settings
from email_agent.db.models import Account, Message, Participant, Person, Role, Thread
from email_agent.enrich.llm import LLMProvider

# Multi-label public suffixes where the registrable name is the third-from-last label
# (e.g. foo.co.uk -> "foo"). Everything else uses the second-from-last label.
_TWO_LEVEL_TLDS = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.in", "com.au", "net.au", "org.au",
    "co.nz", "com.br", "co.jp", "co.za", "com.sg", "com.mx", "co.kr", "com.tr",
}

# Tokens dropped from an LLM-supplied client name so "Ingenico" and "Ingenico Inc."
# collapse to the same key.
_LEGAL_SUFFIXES = {
    "inc", "llc", "ltd", "limited", "corp", "co", "company", "gmbh", "plc",
    "sa", "ag", "pvt", "private", "group", "holdings", "labs",
}

_CLIENT_SYSTEM = (
    "Identify the external client, customer, or company this email thread is about. "
    "Return only the organization's common short name (e.g. 'Kelly', 'Ingenico'). "
    "Return empty if the thread is internal or has no clear external client."
)


def domain_of(email: str) -> str | None:
    """The lowercased domain part of an email address, or None if there isn't one."""
    if not email or "@" not in email:
        return None
    domain = email.rsplit("@", 1)[1].strip().lower()
    return domain or None


def _client_key_from_domain(domain: str) -> str:
    """Registrable label of a domain: kelly.com -> 'kelly', a.foo.co.uk -> 'foo'."""
    labels = domain.split(".")
    if len(labels) < 2:
        return domain
    tld_len = 2 if ".".join(labels[-2:]) in _TWO_LEVEL_TLDS else 1
    return labels[max(0, len(labels) - tld_len - 1)]


def _normalize_name_key(name: str | None) -> str | None:
    """First meaningful token of a client name, lowercased; drops legal suffixes."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", (name or "").lower()) if t not in _LEGAL_SUFFIXES]
    return tokens[0] if tokens else None


def owner_domains(settings: Settings, account: Account | None) -> set[str]:
    """Domains that represent *us*, not a client: the configured owner addresses plus
    the account's own mailbox address. Excluded when picking the client domain."""
    emails = list(settings.owner_emails)
    if account is not None and account.address:
        emails.append(account.address)
    return {d for d in (domain_of(e) for e in emails) if d}


def external_participants(
    session: Session, thread: Thread, settings: Settings, account: Account | None
) -> list[str]:
    """Distinct external (non-owner, non-freemail) participant labels for a thread,
    e.g. ``["Alice (kelly.com)", "bob@kelly.com (kelly.com)"]`` — folded into the
    embedding text so the vector itself reflects the client."""
    owner = owner_domains(settings, account)
    freemail = settings.freemail_set
    rows = session.execute(
        select(Person.display_name, Person.email)
        .join(Participant, Participant.person_id == Person.id)
        .join(Message, Message.id == Participant.message_id)
        .where(Message.thread_id == thread.id)
        .distinct()
    ).all()
    out: list[str] = []
    seen: set[str] = set()
    for name, email in rows:
        d = domain_of(email)
        if not d or d in owner or d in freemail:
            continue
        label = f"{name or email} ({d})"
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def derive_client_key(
    session: Session,
    thread: Thread,
    settings: Settings,
    account: Account | None,
    llm: LLMProvider | None = None,
) -> str | None:
    """The client/org key for a thread: external domain when present, else a name.

    Domain path is deterministic (no LLM). The LLM name fallback only fires for threads
    with no external domain and only when an ``llm`` is supplied (the hybrid contract)."""
    owner = owner_domains(settings, account)
    freemail = settings.freemail_set

    rows = session.execute(
        select(Person.email, Participant.role)
        .join(Participant, Participant.person_id == Person.id)
        .join(Message, Message.id == Participant.message_id)
        .where(Message.thread_id == thread.id)
    ).all()

    counts: dict[str, int] = {}
    has_from: dict[str, bool] = {}
    for email, role in rows:
        d = domain_of(email)
        if not d or d in owner or d in freemail:
            continue
        counts[d] = counts.get(d, 0) + 1
        if role == Role.FROM:
            has_from[d] = True

    if counts:
        # Dominant external domain: most participants, then a sender domain, then
        # lexicographic — fully order-independent so topic ids stay reproducible.
        best = min(counts, key=lambda d: (-counts[d], not has_from.get(d, False), d))
        return _client_key_from_domain(best)

    if llm is not None:
        from email_agent.enrich.schemas import ClientName
        from email_agent.enrich.topics import _thread_repr

        try:
            result = llm.extract(ClientName, _CLIENT_SYSTEM, _thread_repr(session, thread))
        except Exception:
            result = ClientName()
        return _normalize_name_key(result.name)

    return None
