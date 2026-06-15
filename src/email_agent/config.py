"""Application configuration.

Settings are read from environment variables (prefixed ``EMAIL_AGENT_``) and an
optional ``.env`` file. Nothing here is provider-specific beyond defaults — the
LLM/embedding providers are swappable, so these are just the starting choices.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EMAIL_AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Storage -----------------------------------------------------------
    data_dir: Path = Field(default=Path("./data"))
    """Root directory for the SQLite DB, vector index, and downloaded attachments."""

    db_filename: str = "email_agent.db"

    # --- Identity ----------------------------------------------------------
    owner_emails: Annotated[list[str], NoDecode] = Field(default_factory=list)
    """The user's own addresses. Used to compute direct-vs-cc involvement and to
    label action items as owed_by_me vs owed_to_me. Comma-separated in env."""

    @field_validator("owner_emails", "freemail_domains", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        # Accept a comma-separated string from the environment (not just JSON).
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    # --- Auth / multi-user -------------------------------------------------
    session_secret: str | None = None
    """Signing key for the session cookie (env EMAIL_AGENT_SESSION_SECRET).
    Required in production; a dev fallback is used (with a warning) when unset."""
    secret_key: str | None = None
    """Fernet key(s) for encrypting account secrets at rest
    (env EMAIL_AGENT_SECRET_KEY). Comma-separated for key rotation (first encrypts,
    all decrypt). Required to add/use accounts in the web app."""
    allow_registration: bool = True
    """When false, the public /register route is disabled (owner-invite only)."""

    # --- LLM (swappable; LangChain-backed, Gemini first) -------------------
    llm_provider: str = "gemini"
    gemini_api_key: str | None = None
    """Set via env EMAIL_AGENT_GEMINI_API_KEY or .env — never hard-code in source."""
    chat_model: str = "gemini-3.1-flash-lite" #"gemini-flash-latest"
    """Cheap, high-volume model for classification/extraction."""
    synth_model: str = "gemini-flash-latest"
    """Stronger model for status-card synthesis and chat answers."""

    # --- Embeddings + vector index (swappable) -----------------------------
    embedding_provider: str = "hashing"
    """'gemini' (Gemini Embedding 2), 'local' (sentence-transformers), or
    'hashing' (deterministic, dependency-free — used for offline tests)."""
    embedding_model: str = "gemini-embedding-2-preview"
    embedding_dim: int = 768
    vector_store: str = "numpy"
    """'turbovec' (TurboQuant 4-bit), 'sqlite-vec', or 'numpy' (fallback)."""

    # --- Organization ------------------------------------------------------
    freemail_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com",
            "msn.com", "yahoo.com", "icloud.com", "me.com", "aol.com",
            "proton.me", "protonmail.com", "gmx.com", "zoho.com",
        ]
    )
    """Consumer mail providers that are NOT treated as a client/organization when
    deriving a thread's client key (see ``enrich.client_key``). Comma-separated in env."""

    cluster_threshold: float = 0.30
    """Similarity above which a thread joins an existing topic/cluster, measured on
    *mean-centered* vectors (see ``enrich.topics``). Centering is what makes this a
    real threshold: raw cosine on modern embeddings (Gemini) sits at ~0.6-0.9 even
    for unrelated text, so an absolute cosine threshold would merge everything."""
    stale_days: int = 7
    """A topic with no activity for this many days is flagged 'quiet'/stale."""

    # --- Sync / scheduling -------------------------------------------------
    backfill_days: int = 90
    """First sync of an account only fetches mail newer than this many days
    (0 = no bound, fetch the whole mailbox). Ignored once a cursor exists."""
    refresh_minutes: int = 15
    """Interval for the built-in scheduler's refresh job."""

    # --- Privacy -----------------------------------------------------------
    redact_before_cloud: bool = False
    """When true, run the redaction pass before any cloud LLM/embedding call."""

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename

    @property
    def attachments_dir(self) -> Path:
        return self.data_dir / "attachments"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    def account_vector_dir(self, account_id: int) -> Path:
        """Per-account vector index folder (keeps each account's index isolated)."""
        return self.vector_dir / str(account_id)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        self.vector_dir.mkdir(parents=True, exist_ok=True)

    def owns(self, email: str) -> bool:
        return email.strip().lower() in {e.strip().lower() for e in self.owner_emails}

    @property
    def freemail_set(self) -> set[str]:
        """Lowercased set of consumer-mail domains (for client-key derivation)."""
        return {d.strip().lower() for d in self.freemail_domains if d.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
