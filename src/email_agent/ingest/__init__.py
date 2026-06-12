"""Ingest layer: turn normalized messages into stored, threaded, people-resolved data."""

from email_agent.ingest.sync import SyncStats, ingest_message, sync_account

__all__ = ["SyncStats", "ingest_message", "sync_account"]
