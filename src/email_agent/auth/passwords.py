"""Password hashing for local (email+password) accounts.

Uses argon2id via ``pwdlib`` (the maintained successor to passlib). The hasher is
wrapped here so the algorithm stays swappable and the rest of the app never imports
pwdlib directly.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _hasher():
    from pwdlib import PasswordHash

    return PasswordHash.recommended()


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    # Pre-computed hash used to spend ~the same time on a missing-user login,
    # so the response time doesn't reveal whether an email is registered.
    return _hasher().hash("dummy-password-for-timing-equalization")


def hash_password(password: str) -> str:
    return _hasher().hash(password)


def verify_password(password: str, password_hash: str) -> tuple[bool, str | None]:
    """Return ``(is_valid, updated_hash_or_None)``.

    ``updated_hash`` is non-None when the stored hash used outdated parameters and
    should be re-persisted — call sites should save it when present.
    """
    return _hasher().verify_and_update(password, password_hash)


def dummy_verify() -> None:
    """Burn comparable CPU time when the user does not exist (timing-oracle guard)."""
    _hasher().verify("wrong", _dummy_hash())
