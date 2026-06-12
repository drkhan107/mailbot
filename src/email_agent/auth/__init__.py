"""Authentication & secret-handling helpers (passwords, users, session, encryption)."""

from __future__ import annotations

from email_agent.auth.passwords import (
    dummy_verify,
    hash_password,
    verify_password,
)
from email_agent.auth.secrets import (
    decrypt_secret,
    encrypt_secret,
    generate_key,
    secrets_available,
)
from email_agent.auth.sessions import resolve_session_secret
from email_agent.auth.users import (
    adopt_orphan_accounts,
    authenticate,
    normalize_email,
    register_user,
    resolve_cli_user,
)

__all__ = [
    "hash_password",
    "verify_password",
    "dummy_verify",
    "encrypt_secret",
    "decrypt_secret",
    "generate_key",
    "secrets_available",
    "resolve_session_secret",
    "authenticate",
    "register_user",
    "resolve_cli_user",
    "adopt_orphan_accounts",
    "normalize_email",
]
