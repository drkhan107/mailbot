"""Parse a raw RFC-822 message into a ``NormalizedMessage``.

Shared by the fixture connector (now) and the IMAP connector (Phase 1), since
both deal in raw bytes. Gmail/Graph connectors build NormalizedMessage from
their JSON payloads instead.
"""

from __future__ import annotations

import re
from email import message_from_bytes, policy
from email.message import EmailMessage
from email.utils import getaddresses, parsedate_to_datetime

from email_agent.connectors.base import (
    Address,
    NormalizedMessage,
    RawAttachment,
    to_naive_utc,
)

_ANGLE = re.compile(r"<([^>]+)>")
_WS = re.compile(r"\s+")


def _strip_angle(value: str | None) -> str | None:
    if not value:
        return None
    m = _ANGLE.search(value)
    return m.group(1).strip() if m else value.strip()


def _ref_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [m.strip() for m in _ANGLE.findall(value)]


def _addresses(msg: EmailMessage, header: str) -> list[Address]:
    raw = msg.get_all(header, [])
    out: list[Address] = []
    for name, email in getaddresses(raw):
        email = (email or "").strip()
        if email:
            out.append(Address(email=email, name=name.strip() or None))
    return out


def _bodies(msg: EmailMessage) -> tuple[str, str | None, list[RawAttachment]]:
    text_parts: list[str] = []
    html: str | None = None
    attachments: list[RawAttachment] = []

    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        disposition = (part.get_content_disposition() or "").lower()
        ctype = part.get_content_type()
        filename = part.get_filename()

        if disposition == "attachment" or (filename and disposition != "inline"):
            payload = part.get_payload(decode=True) or b""
            attachments.append(
                RawAttachment(
                    filename=filename or "attachment",
                    mime_type=ctype,
                    size=len(payload),
                    content=payload,
                    content_id=_strip_angle(part.get("Content-ID")),
                )
            )
            continue

        if ctype == "text/plain":
            try:
                text_parts.append(part.get_content())
            except Exception:
                payload = part.get_payload(decode=True) or b""
                text_parts.append(payload.decode("utf-8", "replace"))
        elif ctype == "text/html" and html is None:
            try:
                html = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True) or b""
                html = payload.decode("utf-8", "replace")

    body_text = "\n".join(p for p in text_parts if p).strip()
    return body_text, html, attachments


def _snippet(text: str, limit: int = 200) -> str:
    collapsed = _WS.sub(" ", text).strip()
    return collapsed[:limit]


def parse_message(
    raw: bytes,
    provider_id: str,
    *,
    folder: str | None = None,
    flags: list[str] | None = None,
    thread_key: str | None = None,
) -> NormalizedMessage:
    msg: EmailMessage = message_from_bytes(raw, policy=policy.default)  # type: ignore[assignment]

    sender = (_addresses(msg, "From") or [None])[0]
    sent_at = None
    if msg.get("Date"):
        try:
            sent_at = to_naive_utc(parsedate_to_datetime(msg["Date"]))
        except (TypeError, ValueError):
            sent_at = None

    body_text, body_html, attachments = _bodies(msg)

    return NormalizedMessage(
        provider_id=provider_id,
        message_id=_strip_angle(msg.get("Message-ID")),
        in_reply_to=_strip_angle(msg.get("In-Reply-To")),
        references=_ref_list(msg.get("References")),
        thread_key=thread_key,
        subject=(msg.get("Subject") or "").strip(),
        sent_at=sent_at,
        sender=sender,
        to=_addresses(msg, "To"),
        cc=_addresses(msg, "Cc"),
        bcc=_addresses(msg, "Bcc"),
        body_text=body_text,
        body_html=body_html,
        snippet=_snippet(body_text or (body_html or "")),
        folder=folder,
        flags=flags or [],
        attachments=attachments,
        raw_headers={k: v for k, v in msg.items()},
    )
