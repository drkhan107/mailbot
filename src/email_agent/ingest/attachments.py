"""Persist attachments to disk and extract searchable text where possible.

Text/* is decoded inline now. Binary formats (PDF/DOCX/PPTX/XLSX) get a hook here
and real extractors are wired in Phase 2 (pypdf, python-docx, ...). Storing the
bytes now means we can re-extract later without re-downloading.
"""

from __future__ import annotations

import re
from pathlib import Path

from email_agent.config import Settings
from email_agent.connectors.base import RawAttachment
from email_agent.db.models import Attachment

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_TEXT_EXT = {".txt", ".md", ".csv", ".log", ".json", ".xml", ".html", ".htm"}


def _safe_name(name: str) -> str:
    name = Path(name or "attachment").name  # strip any path components
    name = _SAFE.sub("_", name).strip("._") or "attachment"
    return name[:200]


def _extract_text(raw: RawAttachment, path: Path) -> str | None:
    if raw.content is None:
        return None
    is_text = raw.mime_type.startswith("text/") or path.suffix.lower() in _TEXT_EXT
    if is_text:
        return raw.content.decode("utf-8", "replace")
    return None  # binary extraction added in Phase 2


def store_attachment(
    settings: Settings,
    account_id: int,
    message_provider_id: str,
    raw: RawAttachment,
) -> Attachment:
    safe = _safe_name(raw.filename)
    dest_dir = settings.attachments_dir / str(account_id) / _safe_name(message_provider_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / safe

    stored_path: str | None = None
    if raw.content is not None:
        dest.write_bytes(raw.content)
        stored_path = str(dest)

    return Attachment(
        account_id=account_id,
        filename=raw.filename or safe,
        mime_type=raw.mime_type,
        size=raw.size or (len(raw.content) if raw.content else 0),
        stored_path=stored_path,
        extracted_text=_extract_text(raw, dest),
        content_id=raw.content_id,
    )
