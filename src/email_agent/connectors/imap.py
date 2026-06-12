"""Generic IMAP connector (works with most providers).

Incremental sync uses IMAP UIDs scoped by ``UIDVALIDITY``. The persisted cursor is
``"<UIDVALIDITY>:<max_uid>"``; if the server's UIDVALIDITY changes (mailbox
rebuilt), we fall back to a full resync. Credentials come from the account config
(or, preferably, the OS keyring — wired in a later pass).

Not unit-tested offline (needs a live server); validated in the live smoke test.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime

from email_agent.connectors.base import (
    Address,
    MailConnector,
    NormalizedMessage,
    RawAttachment,
    to_naive_utc,
)


class ImapConnector(MailConnector):
    kind = "imap"

    def __init__(
        self,
        host: str,
        username: str,
        password: str,
        folder: str = "INBOX",
        port: int = 993,
        use_ssl: bool = True,
        batch_size: int = 200,
        backfill_since: datetime | None = None,
    ):
        self.host = host
        self.username = username
        self.password = password
        self.folder = folder
        self.port = port
        self.use_ssl = use_ssl
        self.batch_size = batch_size
        self.backfill_since = backfill_since
        self._final_cursor: str | None = None

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def _addr(values) -> list[Address]:
        out: list[Address] = []
        for ev in values or ():
            if ev.email:
                out.append(Address(email=ev.email, name=ev.name or None))
        return out

    def _to_normalized(self, msg) -> NormalizedMessage:
        headers = {k: v[0] if isinstance(v, tuple) else v for k, v in (msg.headers or {}).items()}
        references = _split_refs(headers.get("references", ""))
        sender = self._addr([msg.from_values])[0] if msg.from_values else None

        attachments = [
            RawAttachment(
                filename=att.filename or "attachment",
                mime_type=att.content_type or "application/octet-stream",
                size=att.size or (len(att.payload) if att.payload else 0),
                content=att.payload,
                content_id=att.content_id,
            )
            for att in msg.attachments
        ]

        return NormalizedMessage(
            provider_id=str(msg.uid),
            message_id=_strip(headers.get("message-id")),
            in_reply_to=_strip(headers.get("in-reply-to")),
            references=references,
            thread_key=None,
            subject=msg.subject or "",
            sent_at=to_naive_utc(msg.date),
            sender=sender,
            to=self._addr(msg.to_values),
            cc=self._addr(msg.cc_values),
            bcc=self._addr(msg.bcc_values),
            body_text=msg.text or "",
            body_html=msg.html or None,
            snippet=(msg.text or msg.html or "")[:200],
            folder=self.folder,
            flags=list(msg.flags or ()),
            attachments=attachments,
            raw_headers=headers,
        )

    # --- interface ---------------------------------------------------------
    def fetch(self, cursor: str | None = None) -> Iterator[NormalizedMessage]:
        from imap_tools import AND, MailBox

        box = MailBox(self.host, port=self.port) if self.use_ssl else None
        # imap_tools.MailBox is SSL by default; MailBoxUnencrypted for plain.
        if not self.use_ssl:
            from imap_tools import MailBoxUnencrypted

            box = MailBoxUnencrypted(self.host, port=self.port)

        with box.login(self.username, self.password, initial_folder=self.folder) as mb:
            uidvalidity = str(mb.folder.status(self.folder, ["UIDVALIDITY"]).get("UIDVALIDITY", ""))
            start_uid = 1
            resuming = False
            if cursor:
                prev_validity, _, prev_uid = cursor.partition(":")
                if prev_validity == uidvalidity and prev_uid.isdigit():
                    start_uid = int(prev_uid) + 1  # only messages after the last seen UID
                    resuming = True

            if resuming:
                criteria = AND(uid=f"{start_uid}:*")
            elif self.backfill_since is not None:
                criteria = AND(date_gte=self.backfill_since.date())  # one-time bounded backfill
            else:
                criteria = AND(all=True)
            max_uid = start_uid - 1
            for msg in mb.fetch(criteria, mark_seen=False, bulk=True):
                uid = int(msg.uid) if msg.uid and msg.uid.isdigit() else start_uid
                # 'uid=N:*' can echo the last message even when none are newer; guard it.
                if cursor and uid < start_uid:
                    continue
                max_uid = max(max_uid, uid)
                yield self._to_normalized(msg)

            self._final_cursor = f"{uidvalidity}:{max(max_uid, start_uid - 1)}"

    def final_cursor(self) -> str | None:
        return self._final_cursor


def _strip(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    return value[1:-1] if value.startswith("<") and value.endswith(">") else value


def _split_refs(value: str) -> list[str]:
    import re

    return [m for m in re.findall(r"<([^>]+)>", value or "")]
