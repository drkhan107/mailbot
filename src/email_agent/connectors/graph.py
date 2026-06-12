"""Microsoft Graph connector (Outlook / Microsoft 365).

Auth: an OAuth access token in the OS keyring (acquired via MSAL out of band;
device-code/auth-code helpers can be added later). Incremental sync uses Graph's
delta query — the persisted cursor is the ``@odata.deltaLink`` returned at the end
of a run. ``thread_key`` is set from Graph's native ``conversationId``;
In-Reply-To/References come from ``internetMessageHeaders``.

Not unit-tested offline (needs Microsoft OAuth); validated in a live run.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from datetime import datetime

from dateutil import parser as dateparser

from email_agent.connectors.base import (
    Address,
    MailConnector,
    NormalizedMessage,
    RawAttachment,
    to_naive_utc,
)

_BASE = "https://graph.microsoft.com/v1.0"
_SELECT = (
    "id,internetMessageId,conversationId,subject,from,toRecipients,ccRecipients,"
    "bccRecipients,sentDateTime,receivedDateTime,body,bodyPreview,hasAttachments,"
    "internetMessageHeaders"
)


class GraphConnector(MailConnector):
    kind = "graph"

    def __init__(
        self,
        access_token: str,
        folder: str = "inbox",
        page_size: int = 50,
        backfill_since: datetime | None = None,
    ):
        self.access_token = access_token
        self.folder = folder
        self.page_size = page_size
        self.backfill_since = backfill_since
        self._final_cursor: str | None = None

    # --- mapping helpers ---------------------------------------------------
    @staticmethod
    def _addr(recipient: dict | None) -> Address | None:
        if not recipient:
            return None
        ea = recipient.get("emailAddress", {})
        if not ea.get("address"):
            return None
        return Address(email=ea["address"], name=ea.get("name") or None)

    def _addr_list(self, recipients: list[dict] | None) -> list[Address]:
        out = []
        for r in recipients or []:
            a = self._addr(r)
            if a:
                out.append(a)
        return out

    @staticmethod
    def _headers_map(headers: list[dict] | None) -> dict[str, str]:
        return {h["name"].lower(): h["value"] for h in (headers or []) if h.get("name")}

    def _to_normalized(self, client, item: dict) -> NormalizedMessage:
        hdrs = self._headers_map(item.get("internetMessageHeaders"))
        body = item.get("body") or {}
        is_html = (body.get("contentType") or "").lower() == "html"
        content = body.get("content") or ""
        sent = item.get("sentDateTime") or item.get("receivedDateTime")

        attachments: list[RawAttachment] = []
        if item.get("hasAttachments"):
            attachments = self._fetch_attachments(client, item["id"])

        import re

        refs = re.findall(r"<([^>]+)>", hdrs.get("references", ""))
        in_reply = hdrs.get("in-reply-to", "").strip().strip("<>") or None

        return NormalizedMessage(
            provider_id=item["id"],
            message_id=(item.get("internetMessageId") or "").strip().strip("<>") or None,
            in_reply_to=in_reply,
            references=refs,
            thread_key=item.get("conversationId"),
            subject=item.get("subject") or "",
            sent_at=to_naive_utc(dateparser.isoparse(sent)) if sent else None,
            sender=self._addr(item.get("from")),
            to=self._addr_list(item.get("toRecipients")),
            cc=self._addr_list(item.get("ccRecipients")),
            bcc=self._addr_list(item.get("bccRecipients")),
            body_text="" if is_html else content,
            body_html=content if is_html else None,
            snippet=item.get("bodyPreview") or "",
            folder=self.folder,
            attachments=attachments,
            raw_headers=hdrs,
        )

    def _fetch_attachments(self, client, message_id: str) -> list[RawAttachment]:
        resp = client.get(f"{_BASE}/me/messages/{message_id}/attachments")
        resp.raise_for_status()
        out: list[RawAttachment] = []
        for att in resp.json().get("value", []):
            if att.get("@odata.type", "").endswith("fileAttachment"):
                raw = base64.b64decode(att["contentBytes"]) if att.get("contentBytes") else None
                out.append(
                    RawAttachment(
                        filename=att.get("name", "attachment"),
                        mime_type=att.get("contentType", "application/octet-stream"),
                        size=att.get("size", len(raw) if raw else 0),
                        content=raw,
                        content_id=att.get("contentId"),
                    )
                )
        return out

    # --- interface ---------------------------------------------------------
    def fetch(self, cursor: str | None = None) -> Iterator[NormalizedMessage]:
        import httpx

        url = cursor or (
            f"{_BASE}/me/mailFolders/{self.folder}/messages/delta"
            f"?$select={_SELECT}&$top={self.page_size}"
        )
        with httpx.Client(
            headers={"Authorization": f"Bearer {self.access_token}"}, timeout=60.0
        ) as client:
            while url:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
                for item in data.get("value", []):
                    if item.get("@removed"):
                        continue
                    # One-time bounded backfill: skip older mail on the first run.
                    if cursor is None and self.backfill_since is not None:
                        raw_dt = item.get("receivedDateTime") or item.get("sentDateTime")
                        if raw_dt and to_naive_utc(dateparser.isoparse(raw_dt)) < self.backfill_since:
                            continue
                    yield self._to_normalized(client, item)
                if data.get("@odata.nextLink"):
                    url = data["@odata.nextLink"]
                else:
                    self._final_cursor = data.get("@odata.deltaLink")
                    url = None

    def final_cursor(self) -> str | None:
        return self._final_cursor
