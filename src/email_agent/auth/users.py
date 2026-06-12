"""User accounts: registration, credential verification, CLI user resolution.

The web app and the CLI share these so user handling never lives in route code.
Legacy databases park their accounts on an inactive placeholder user (see
``db.migrate``); the first *login-capable* user to register adopts them.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from email_agent.auth.passwords import dummy_verify, hash_password, verify_password
from email_agent.db.migrate import LEGACY_USER_EMAIL
from email_agent.db.models import Account, User

MIN_PASSWORD_LEN = 8
CLI_USER_EMAIL = "local@localhost"


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def _login_capable_users(session: Session) -> int:
    """Users who could sign in to the web app (have a password or SSO identity)."""
    return session.scalar(
        select(func.count(User.id)).where(
            or_(User.password_hash.is_not(None), User.sso_provider.is_not(None))
        )
    )


def register_user(
    session: Session, email: str, password: str, display_name: str | None = None
) -> User:
    """Create an email+password user. Raises ``ValueError`` on invalid input.

    The first login-capable user adopts any unclaimed legacy accounts.
    """
    email = normalize_email(email)
    if "@" not in email:
        raise ValueError("Enter a valid email address.")
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if session.scalar(select(User).where(func.lower(User.email) == email)) is not None:
        raise ValueError("That email is already registered.")

    first = _login_capable_users(session) == 0
    user = User(
        email=email,
        display_name=(display_name or "").strip() or None,
        password_hash=hash_password(password),
    )
    session.add(user)
    session.flush()
    if first:
        adopt_orphan_accounts(session, user)
    return user


def authenticate(session: Session, email: str, password: str) -> User | None:
    """Verify credentials; returns the user or ``None`` (one generic failure).

    Burns comparable CPU when the user is missing/passwordless so response timing
    does not reveal whether an email is registered. Upgrades outdated hashes and
    stamps ``last_login_at`` on success.
    """
    user = session.scalar(
        select(User).where(func.lower(User.email) == normalize_email(email))
    )
    if user is None or not user.password_hash:
        dummy_verify()
        return None
    try:
        ok, new_hash = verify_password(password, user.password_hash)
    except Exception:  # unreadable/corrupt stored hash -> treat as failed login
        return None
    if not ok or not user.is_active:
        return None
    if new_hash:
        user.password_hash = new_hash
    user.last_login_at = datetime.now(timezone.utc)
    return user


def adopt_orphan_accounts(session: Session, user: User) -> int:
    """Move accounts parked on the legacy placeholder to ``user``; drop the placeholder."""
    placeholder = session.scalar(select(User).where(User.email == LEGACY_USER_EMAIL))
    if placeholder is None:
        return 0
    moved = session.execute(
        update(Account).where(Account.user_id == placeholder.id).values(user_id=user.id)
    ).rowcount
    session.flush()
    session.delete(placeholder)
    return moved


def resolve_cli_user(session: Session, email: str | None = None) -> User:
    """The user CLI commands act as.

    ``--user EMAIL`` selects (or creates) that user; otherwise the sole existing
    user is used, or a passwordless local user is created on first CLI use.
    Ambiguity (several users, no ``--user``) is an error, never a guess.
    """
    if email:
        e = normalize_email(email)
        user = session.scalar(select(User).where(func.lower(User.email) == e))
        if user is None:
            user = User(email=e, display_name=e)
            session.add(user)
            session.flush()
        return user
    users = list(session.scalars(select(User).where(User.email != LEGACY_USER_EMAIL)))
    if len(users) == 1:
        return users[0]
    if not users:
        user = User(email=CLI_USER_EMAIL, display_name="Local CLI user")
        session.add(user)
        session.flush()
        return user
    raise ValueError("Multiple users exist — pass --user EMAIL to pick one.")
