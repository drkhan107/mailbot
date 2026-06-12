"""Resolve email addresses to ``Person`` rows (get-or-create, identity-keyed).

People are scoped *per account*: the same human writing to two of your accounts is
two ``Person`` rows, one in each account's brain. Identity within an account is the
normalized email; ``is_owner`` marks the owner address(es) *of that account*.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.connectors.base import Address
from email_agent.db.models import Person


def resolve_person(
    session: Session,
    address: Address,
    account_id: int,
    owner_emails: set[str],
) -> Person:
    """Find or create the Person for an address within ``account_id``."""
    email = address.normalized
    is_owner = email in owner_emails
    person = session.scalar(
        select(Person).where(Person.account_id == account_id, Person.email == email)
    )
    if person is None:
        person = Person(
            account_id=account_id,
            email=email,
            display_name=address.name,
            is_owner=is_owner,
        )
        session.add(person)
        session.flush()
        return person

    # Backfill a display name if we learn one later; keep owner flag current.
    if not person.display_name and address.name:
        person.display_name = address.name
    if is_owner:
        person.is_owner = True
    return person
