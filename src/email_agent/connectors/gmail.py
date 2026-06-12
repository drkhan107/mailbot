"""Gmail API connector.

Auth: an OAuth user-token JSON (access + refresh) stored in the OS keyring; the
connector refreshes it as needed. Incremental sync uses Gmail's ``historyId``;
on the first run (or if the stored historyId is too old) it falls back to a full
message list. Each message is fetched in ``raw`` format and parsed by the shared
``.eml`` parser, so threading/attachment handling matches every other source.
``thread_key`` is set from Gmail's native ``threadId``.

Not unit-tested offline (needs Google OAuth); validated in a live run.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from datetime import datetime

from email_agent.connectors.base import MailConnector, NormalizedMessage
from email_agent.connectors.eml import parse_message

_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


class GmailConnector(MailConnector):
    kind = "gmail"

    def __init__(
        self,
        token_json: str,
        query: str = "",
        page_size: int = 200,
        backfill_since: datetime | None = None,
    ):
        self._token_json = token_json
        self.query = query  # e.g. "in:inbox -category:promotions"
        self.page_size = page_size
        self.backfill_since = backfill_since
        self._final_cursor: str | None = None

    def _effective_query(self) -> str:
        # Bound the one-time backfill with Gmail's date operator.
        parts = [self.query] if self.query else []
        if self.backfill_since is not None:
            parts.append(f"after:{self.backfill_since:%Y/%m/%d}")
        return " ".join(parts)

    def _service(self):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials.from_authorized_user_info(json.loads(self._token_json), _SCOPES)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        return build("gmail", "v1", credentials=creds, cache_discovery=False)

    def _ids_full(self, service) -> Iterator[str]:
        token = None
        query = self._effective_query() or None
        while True:
            resp = (
                service.users()
                .messages()
                .list(userId="me", q=query, maxResults=self.page_size, pageToken=token)
                .execute()
            )
            for m in resp.get("messages", []):
                yield m["id"]
            token = resp.get("nextPageToken")
            if not token:
                break

    def _ids_since(self, service, start_history_id: str) -> Iterator[str]:
        token = None
        seen: set[str] = set()
        while True:
            resp = (
                service.users()
                .history()
                .list(
                    userId="me",
                    startHistoryId=start_history_id,
                    historyTypes=["messageAdded"],
                    pageToken=token,
                )
                .execute()
            )
            for h in resp.get("history", []):
                for added in h.get("messagesAdded", []):
                    mid = added["message"]["id"]
                    if mid not in seen:
                        seen.add(mid)
                        yield mid
            token = resp.get("nextPageToken")
            if not token:
                break

    def fetch(self, cursor: str | None = None) -> Iterator[NormalizedMessage]:
        from googleapiclient.errors import HttpError

        service = self._service()
        # Capture the current historyId up front so the next run resumes here.
        self._final_cursor = service.users().getProfile(userId="me").execute().get("historyId")

        if cursor:
            try:
                ids = list(self._ids_since(service, cursor))
            except HttpError:
                ids = list(self._ids_full(service))  # historyId expired -> full resync
        else:
            ids = list(self._ids_full(service))

        for mid in ids:
            msg = service.users().messages().get(userId="me", id=mid, format="raw").execute()
            raw = base64.urlsafe_b64decode(msg["raw"].encode("ascii"))
            yield parse_message(
                raw,
                provider_id=mid,
                folder="INBOX",
                thread_key=msg.get("threadId"),
            )

    def final_cursor(self) -> str | None:
        return self._final_cursor
