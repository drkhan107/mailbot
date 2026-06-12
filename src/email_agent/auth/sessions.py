"""Resolution of the session-cookie signing key.

Production sets ``EMAIL_AGENT_SESSION_SECRET``. When unset, a process-ephemeral
key is generated (documented dev fallback) — sessions then expire on restart and
cannot be shared between processes, so a warning is emitted once.
"""

from __future__ import annotations

import secrets
import warnings

from email_agent.config import Settings, get_settings

_dev_secret: str | None = None


def resolve_session_secret(settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    if settings.session_secret:
        return settings.session_secret
    global _dev_secret
    if _dev_secret is None:
        _dev_secret = secrets.token_urlsafe(32)
        warnings.warn(
            "EMAIL_AGENT_SESSION_SECRET is not set — using an ephemeral dev key; "
            "sessions will not survive a server restart.",
            RuntimeWarning,
            stacklevel=2,
        )
    return _dev_secret
