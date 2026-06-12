"""email_agent — a provider-agnostic, local-first second brain for your email.

Organizes threads into topics/projects, tracks status and commitments, and lets
you ask questions about your inbox. See the package modules for the layers:

- ``connectors``: pluggable mail sources (IMAP/POP, Gmail, Microsoft Graph).
- ``db``: SQLite storage (messages, threads, people, topics, action items, ...).
- ``ingest``: normalize/dedupe/thread mail and resolve people + roles.
- ``enrich``: embeddings, vector store, and the LangChain-backed LLM provider.
- ``features``: status cards, waiting-on boards, chat, and digests.
"""

__version__ = "0.1.0"
