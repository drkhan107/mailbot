"""Encryption of account connection secrets at rest.

IMAP passwords / OAuth token JSON are stored in the ``accounts.secret_enc`` column,
encrypted with Fernet. ``MultiFernet`` supports key rotation: the env var
``EMAIL_AGENT_SECRET_KEY`` may hold several comma-separated keys — the first encrypts,
all are tried on decrypt. This replaces the OS keyring (which keys by account name and
breaks once names are no longer globally unique across users / on a shared server).
"""

from __future__ import annotations

from email_agent.config import Settings, get_settings


def secrets_available(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.secret_key)


def _fernet(settings: Settings):
    from cryptography.fernet import Fernet, MultiFernet

    raw = settings.secret_key
    if not raw:
        raise RuntimeError(
            "EMAIL_AGENT_SECRET_KEY is not set; cannot encrypt/decrypt account "
            "secrets. Generate one with: python -m email_agent.auth.secrets"
        )
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    return MultiFernet([Fernet(k.encode("utf-8")) for k in keys])


def encrypt_secret(plaintext: str, settings: Settings | None = None) -> bytes:
    settings = settings or get_settings()
    return _fernet(settings).encrypt(plaintext.encode("utf-8"))


def decrypt_secret(token: bytes, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    return _fernet(settings).decrypt(token).decode("utf-8")


def generate_key() -> str:
    """Return a fresh urlsafe-base64 Fernet key for EMAIL_AGENT_SECRET_KEY."""
    from cryptography.fernet import Fernet

    return Fernet.generate_key().decode("ascii")


if __name__ == "__main__":  # convenience: `python -m email_agent.auth.secrets`
    print(generate_key())
