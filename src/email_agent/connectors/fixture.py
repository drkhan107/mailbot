"""A connector backed by ``.eml`` files on disk.

Lets the entire pipeline run offline (tests, demos, development) with no live
mailbox. Files are read in sorted order; the filename is used as the provider id.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from email_agent.connectors.base import MailConnector, NormalizedMessage
from email_agent.connectors.eml import parse_message


class FixtureConnector(MailConnector):
    kind = "fixture"

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _eml_files(self) -> list[Path]:
        return sorted(self.directory.glob("*.eml"))

    def fetch(self, cursor: str | None = None) -> Iterator[NormalizedMessage]:
        for path in self._eml_files():
            # Cursor is the last-consumed filename; skip anything <= it.
            if cursor is not None and path.name <= cursor:
                continue
            raw = path.read_bytes()
            yield parse_message(raw, provider_id=path.name, folder="INBOX")

    def cursor_for(self, message: NormalizedMessage) -> str | None:
        return message.provider_id
