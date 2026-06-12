"""Shared test helpers.

The multi-user schema requires every ``Account`` to have an owning ``User`` —
``make_account`` creates (or reuses) one so tests stay one-liners.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from email_agent.db.models import Account, User

TEST_USER_EMAIL = "owner@test.local"


@pytest.fixture(autouse=True)
def _offline_embeddings(monkeypatch):
    """Keep the whole suite offline regardless of the developer's ``.env``.

    ``Settings`` reads the project ``.env`` (env vars take precedence over it), so a
    real ``EMAIL_AGENT_EMBEDDING_PROVIDER=gemini`` there would otherwise make the
    embedding tests hit the network. Pin the deterministic offline stack instead.
    """
    monkeypatch.setenv("EMAIL_AGENT_EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("EMAIL_AGENT_EMBEDDING_DIM", "768")
    monkeypatch.setenv("EMAIL_AGENT_VECTOR_STORE", "numpy")
    # Same .env-leak hazard for the Fernet key. An env var only *overrides* the
    # .env file (it doesn't hide it), so blank it out — secrets_available() treats
    # "" as unset. Tests that exercise secret storage set a real key, which wins.
    monkeypatch.setenv("EMAIL_AGENT_SECRET_KEY", "")


def make_user(session: Session, email: str = TEST_USER_EMAIL) -> User:
    user = session.scalar(select(User).where(User.email == email))
    if user is None:
        user = User(email=email, display_name="Test Owner")
        session.add(user)
        session.flush()
    return user


def make_account(session: Session, name: str = "t", kind: str = "fixture", **kwargs) -> Account:
    """Added + flushed Account owned by the shared test user."""
    user = make_user(session)
    account = Account(user_id=user.id, name=name, kind=kind, **kwargs)
    session.add(account)
    session.flush()
    return account
