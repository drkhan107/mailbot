"""Pluggable mail connectors."""

from __future__ import annotations

from email_agent.connectors.base import (
    Address,
    MailConnector,
    NormalizedMessage,
    RawAttachment,
)
from email_agent.connectors.fixture import FixtureConnector

__all__ = [
    "Address",
    "FixtureConnector",
    "MailConnector",
    "NormalizedMessage",
    "RawAttachment",
    "build_connector",
    "connector_from_account",
    "forget_account_secret",
    "resolve_account_secret",
    "store_account_secret",
    "KEYRING_SERVICE",
]

KEYRING_SERVICE = "email_agent"


def build_connector(kind: str, **kwargs) -> MailConnector:
    """Factory: construct a connector by kind from explicit kwargs."""
    kind = kind.lower()
    if kind == "fixture":
        return FixtureConnector(**kwargs)
    if kind == "imap":
        from email_agent.connectors.imap import ImapConnector

        return ImapConnector(**kwargs)
    if kind == "gmail":
        from email_agent.connectors.gmail import GmailConnector

        return GmailConnector(**kwargs)
    if kind == "graph":
        from email_agent.connectors.graph import GraphConnector

        return GraphConnector(**kwargs)
    raise ValueError(f"Unknown connector kind: {kind!r}")


def _keyring_secret(account_name: str) -> str | None:
    try:
        import keyring

        return keyring.get_password(KEYRING_SERVICE, account_name)
    except Exception:
        return None


def store_account_secret(account, plaintext: str, settings=None) -> None:
    """Encrypt ``plaintext`` into ``account.secret_enc`` (persisted on commit)."""
    from email_agent.auth.secrets import encrypt_secret
    from email_agent.config import get_settings

    settings = settings or get_settings()
    account.secret_enc = encrypt_secret(plaintext, settings)


def forget_account_secret(account) -> None:
    """Best-effort removal of an account's secret from the legacy OS keyring.

    The encrypted ``secret_enc`` column is dropped with the account row itself;
    this only clears the keyring fallback (keyed by account name) used by keyless
    setups. Silently does nothing if keyring is unavailable or holds no entry.
    """
    try:
        import keyring

        keyring.delete_password(KEYRING_SERVICE, account.name)
    except Exception:
        pass


def resolve_account_secret(account, settings=None) -> str | None:
    """Return the account's connection secret (IMAP password / OAuth token JSON).

    Prefers the encrypted ``secret_enc`` column; falls back to the legacy OS keyring
    (keyed by account name) and lazily migrates it into ``secret_enc`` so the next
    run reads it from the DB. Returns ``None`` if no secret is stored anywhere.
    """
    from email_agent.auth.secrets import decrypt_secret, secrets_available
    from email_agent.config import get_settings

    settings = settings or get_settings()
    if getattr(account, "secret_enc", None):
        return decrypt_secret(account.secret_enc, settings)

    legacy = _keyring_secret(account.name)
    if legacy is not None and secrets_available(settings):
        try:  # lazy migration: caller's session commit persists it
            store_account_secret(account, legacy, settings)
        except Exception:
            pass
    return legacy


def connector_from_account(account, settings=None) -> MailConnector:
    """Build a connector for a stored Account, resolving its encrypted secret.

    ``account.config`` holds non-secret connection settings; the password/token is
    stored encrypted in ``account.secret_enc`` (Fernet). The one-time backfill window
    (``settings.backfill_days``) is passed to real providers; the connector applies it
    only on the first sync (empty cursor).
    """
    from datetime import datetime, timedelta, timezone

    from email_agent.config import get_settings

    settings = settings or get_settings()
    kind = account.kind.lower()
    config = dict(account.config or {})

    backfill_days = int(config.get("backfill_days", settings.backfill_days))
    backfill_since = None
    if backfill_days and backfill_days > 0:
        backfill_since = (
            datetime.now(timezone.utc) - timedelta(days=backfill_days)
        ).replace(tzinfo=None)

    if kind == "fixture":
        return build_connector("fixture", **config)

    if kind == "imap":
        password = resolve_account_secret(account, settings)
        if password is None:
            raise RuntimeError(
                f"No stored password for account '{account.name}'. "
                f"Run: email-agent accounts set-secret {account.name}"
            )
        return build_connector(
            "imap",
            host=config["host"],
            username=config.get("username", account.address),
            password=password,
            folder=config.get("folder", "INBOX"),
            port=int(config.get("port", 993)),
            use_ssl=bool(config.get("use_ssl", True)),
            backfill_since=backfill_since,
        )

    if kind == "gmail":
        token = resolve_account_secret(account, settings)
        if token is None:
            raise RuntimeError(
                f"No stored OAuth token for '{account.name}'. "
                f"Store the authorized-user JSON via: email-agent accounts set-secret {account.name}"
            )
        return build_connector(
            "gmail", token_json=token, query=config.get("query", ""), backfill_since=backfill_since
        )

    if kind == "graph":
        token = resolve_account_secret(account, settings)
        if token is None:
            raise RuntimeError(
                f"No stored access token for '{account.name}'. "
                f"Store it via: email-agent accounts set-secret {account.name}"
            )
        return build_connector(
            "graph",
            access_token=token,
            folder=config.get("folder", "inbox"),
            backfill_since=backfill_since,
        )

    raise ValueError(f"Unknown connector kind: {kind!r}")
