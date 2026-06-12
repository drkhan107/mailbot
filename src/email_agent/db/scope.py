"""Account-scoping query helpers.

Every per-account model carries an ``account_id``. These helpers make the account
filter the default for both list and detail queries so isolation is enforced
uniformly and IDOR (reading another tenant's row by guessing a sequential id) is
structurally impossible: a detail lookup that doesn't match the active account(s)
returns ``None`` (treated identically to "not found").

``account_ids`` may be a single id or any iterable of ids (a user may own several
mail accounts; routes scope to all of them at once).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

T = TypeVar("T")

AccountIds = int | Iterable[int]


def account_filter(model: type[T], account_ids: AccountIds):
    """SQL predicate restricting ``model`` rows to the given account(s)."""
    if isinstance(account_ids, int):
        return model.account_id == account_ids
    return model.account_id.in_(list(account_ids))


def scoped(model: type[T], account_ids: AccountIds):
    """A ``select(model)`` already filtered to the account(s) — base for list queries."""
    return select(model).where(account_filter(model, account_ids))


def get_scoped(session: Session, model: type[T], obj_id: int, account_ids: AccountIds) -> T | None:
    """Fetch one row by id *only if* it belongs to the account(s) (else ``None``).

    Use on every detail route in place of ``session.get(model, id)`` for any
    user-supplied id.
    """
    return session.scalar(
        select(model).where(model.id == obj_id, account_filter(model, account_ids))
    )
