"""Backend auth tests: registration, credential verification, legacy adoption."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from email_agent.auth import authenticate, register_user
from email_agent.auth.users import resolve_cli_user
from email_agent.config import Settings
from email_agent.db.migrate import LEGACY_USER_EMAIL
from email_agent.db.models import Account, User
from email_agent.db.session import init_db, reset_engine, session_scope


@pytest.fixture
def settings(tmp_path):
    reset_engine()
    s = Settings(data_dir=tmp_path)
    init_db(s)
    yield s
    reset_engine()


def test_register_validates_input(settings):
    with session_scope(settings) as session:
        with pytest.raises(ValueError, match="valid email"):
            register_user(session, "not-an-email", "long-enough-pw")
        with pytest.raises(ValueError, match="at least"):
            register_user(session, "a@b.c", "short")
        register_user(session, "a@b.c", "long-enough-pw")
        with pytest.raises(ValueError, match="already registered"):
            register_user(session, "A@B.C ", "long-enough-pw")  # same address, normalized


def test_password_is_hashed_not_stored(settings):
    with session_scope(settings) as session:
        user = register_user(session, "a@b.c", "long-enough-pw")
        assert user.password_hash != "long-enough-pw"
        assert user.password_hash.startswith("$argon2")


def test_authenticate(settings):
    with session_scope(settings) as session:
        register_user(session, "a@b.c", "long-enough-pw")
    with session_scope(settings) as session:
        assert authenticate(session, "nobody@b.c", "long-enough-pw") is None
        assert authenticate(session, "a@b.c", "wrong-password") is None
        user = authenticate(session, " A@b.c", "long-enough-pw")
        assert user is not None
        assert user.last_login_at is not None


def test_inactive_user_cannot_authenticate(settings):
    with session_scope(settings) as session:
        user = register_user(session, "a@b.c", "long-enough-pw")
        user.is_active = False
    with session_scope(settings) as session:
        assert authenticate(session, "a@b.c", "long-enough-pw") is None


def test_first_registered_user_adopts_legacy_accounts(settings):
    # Simulate what the migration leaves behind: an inactive placeholder owning
    # the accounts of a pre-multi-user database.
    with session_scope(settings) as session:
        placeholder = User(
            email=LEGACY_USER_EMAIL, display_name="Unclaimed legacy accounts", is_active=False
        )
        session.add(placeholder)
        session.flush()
        session.add(Account(user_id=placeholder.id, name="old-imap", kind="imap"))

    with session_scope(settings) as session:
        first = register_user(session, "owner@b.c", "long-enough-pw")
        account = session.scalar(select(Account).where(Account.name == "old-imap"))
        assert account.user_id == first.id
        assert session.scalar(select(User).where(User.email == LEGACY_USER_EMAIL)) is None

    # The *second* user must not adopt anything.
    with session_scope(settings) as session:
        second = register_user(session, "later@b.c", "long-enough-pw")
        account = session.scalar(select(Account).where(Account.name == "old-imap"))
        assert account.user_id != second.id


def test_resolve_cli_user(settings):
    with session_scope(settings) as session:
        # No users -> a passwordless local user is created (cannot log in to web).
        local = resolve_cli_user(session)
        assert local.email == "local@localhost"
        assert local.password_hash is None
        # Sole user -> picked without --user.
        assert resolve_cli_user(session).id == local.id
        # Several users -> ambiguous unless --user is passed.
        register_user(session, "a@b.c", "long-enough-pw")
        with pytest.raises(ValueError, match="--user"):
            resolve_cli_user(session)
        assert resolve_cli_user(session, "a@b.c").email == "a@b.c"
