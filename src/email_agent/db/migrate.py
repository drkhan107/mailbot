"""Idempotent schema upgrade for the single-user -> multi-user move.

Older databases predate the ``users`` table: ``accounts`` has no ``user_id`` /
``secret_enc`` and the per-account tables (people, threads, topics, attachments,
action_items, digests, enrichment_state) have no ``account_id``. SQLite cannot add
NOT NULL columns or change primary keys in place, so ``ensure_schema`` rebuilds each
out-of-date table: rename it aside, let ``create_all`` recreate the canonical table,
then ``INSERT ... SELECT`` the rows back with the new scope columns backfilled
(derived through ``messages``, which always carried ``account_id``). Primary keys are
preserved, so cross-table references (``participants.person_id`` etc.) stay valid.

A legacy database cannot know which *user* owns its accounts, so they are parked on
an inactive placeholder user (``LEGACY_USER_EMAIL``, no password -> cannot log in).
The first user who registers adopts them — see ``auth.users.adopt_orphan_accounts``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import Connection, Engine, inspect

from email_agent.config import Settings, get_settings
from email_agent.db.models import Base

LEGACY_USER_EMAIL = "legacy-unclaimed@localhost"

# Legacy single-user vector indexes lived flat in ``data/vectors/<name>.*``; the
# multi-user code reads per-account indexes in ``data/vectors/<account_id>/<name>.*``.
# Each entry maps an index name to (id prefix, table whose row owns the account).
_LEGACY_VECTOR_INDEXES = (
    ("messages", "msg:", "messages"),
    ("topics", "topic:", "topics"),
)

# Tables that need a rebuild when this marker column is absent.
_REBUILD_MARKERS = {
    "accounts": "user_id",
    "people": "account_id",
    "threads": "account_id",
    "topics": "account_id",
    "attachments": "account_id",
    "action_items": "account_id",
    "digests": "account_id",
    "enrichment_state": "account_id",
}

# Backfill SQL for columns the legacy table lacks. ``src`` is the renamed legacy
# table; ids are unchanged, so joins through ``messages`` resolve the owning account.
_FALLBACK = "(SELECT MIN(id) FROM accounts)"
_BACKFILL: dict[tuple[str, str], str] = {
    ("accounts", "secret_enc"): "NULL",
    # accounts.user_id is the placeholder user, substituted at runtime.
    ("people", "account_id"): (
        "COALESCE((SELECT m.account_id FROM participants pa "
        "JOIN messages m ON m.id = pa.message_id WHERE pa.person_id = src.id "
        "GROUP BY m.account_id ORDER BY COUNT(*) DESC, m.account_id LIMIT 1), "
        f"{_FALLBACK})"
    ),
    ("threads", "account_id"): (
        "COALESCE((SELECT m.account_id FROM messages m WHERE m.thread_id = src.id "
        f"ORDER BY m.account_id LIMIT 1), {_FALLBACK})"
    ),
    ("topics", "account_id"): (
        "COALESCE((SELECT m.account_id FROM thread_topics tt "
        "JOIN messages m ON m.thread_id = tt.thread_id WHERE tt.topic_id = src.id "
        "GROUP BY m.account_id ORDER BY COUNT(*) DESC, m.account_id LIMIT 1), "
        f"{_FALLBACK})"
    ),
    # 'client' is derived later (re-cluster), so a legacy rebuild just leaves it empty.
    ("topics", "client"): "NULL",
    ("attachments", "account_id"): (
        "COALESCE((SELECT m.account_id FROM messages m WHERE m.id = src.message_id), "
        f"{_FALLBACK})"
    ),
    ("action_items", "account_id"): (
        "COALESCE((SELECT m.account_id FROM messages m WHERE m.id = src.source_message_id), "
        "(SELECT m.account_id FROM thread_topics tt "
        "JOIN messages m ON m.thread_id = tt.thread_id WHERE tt.topic_id = src.topic_id "
        "GROUP BY m.account_id ORDER BY COUNT(*) DESC, m.account_id LIMIT 1), "
        f"{_FALLBACK})"
    ),
    ("digests", "account_id"): _FALLBACK,
    ("enrichment_state", "account_id"): _FALLBACK,
}


def _add_column_if_missing(conn: Connection, table: str, column: str, ddl_type: str) -> None:
    """Add a nullable column to an existing table if it isn't there yet.

    ``create_all`` only creates *missing tables*, never new columns on existing ones,
    and the rebuild path only fires for the legacy single-user markers — so a plain
    new nullable column (e.g. ``topics.client``) needs this. Idempotent: guarded by a
    presence check, and SQLite ``ADD COLUMN`` of a nullable column is instant."""
    cols = {c["name"] for c in inspect(conn).get_columns(table)}
    if column not in cols:
        conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


def _ensure_columns(conn: Connection) -> None:
    """Backfill columns added after the multi-user migration (post ``create_all``)."""
    _add_column_if_missing(conn, "topics", "client", "VARCHAR(255)")


def _tables_needing_rebuild(conn: Connection) -> list[str]:
    insp = inspect(conn)
    existing = set(insp.get_table_names())
    out = []
    for table, marker in _REBUILD_MARKERS.items():
        if table in existing:
            cols = {c["name"] for c in insp.get_columns(table)}
            if marker not in cols:
                out.append(table)
    return out


def _ensure_placeholder_user(conn: Connection) -> int:
    """Insert (or find) the inactive owner for unclaimed legacy accounts."""
    row = conn.exec_driver_sql(
        "SELECT id FROM users WHERE email = ?", (LEGACY_USER_EMAIL,)
    ).fetchone()
    if row is not None:
        return int(row[0])
    conn.exec_driver_sql(
        "INSERT INTO users (email, display_name, password_hash, sso_provider, "
        "sso_subject, is_active, created_at) VALUES (?, ?, NULL, NULL, NULL, 0, ?)",
        (LEGACY_USER_EMAIL, "Unclaimed legacy accounts", datetime.now(timezone.utc)),
    )
    row = conn.exec_driver_sql(
        "SELECT id FROM users WHERE email = ?", (LEGACY_USER_EMAIL,)
    ).fetchone()
    return int(row[0])


def _rebuild(conn: Connection, table: str, old_cols: list[str], placeholder_id: int | None) -> None:
    new_cols = [c.name for c in Base.metadata.tables[table].columns]
    exprs = []
    for col in new_cols:
        if col in old_cols:
            exprs.append(f"src.{col}")
        elif table == "accounts" and col == "user_id":
            exprs.append(str(placeholder_id))
        else:
            exprs.append(_BACKFILL[(table, col)])
    conn.exec_driver_sql(
        f"INSERT INTO {table} ({', '.join(new_cols)}) "
        f"SELECT {', '.join(exprs)} FROM {table}__legacy AS src"
    )


def ensure_schema(engine: Engine) -> None:
    """Create missing tables and upgrade legacy single-user tables in place."""
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        stale = _tables_needing_rebuild(conn)
        if not stale:
            Base.metadata.create_all(conn)
            _ensure_columns(conn)
            return

        # PRAGMAs are per-connection and must be set outside a transaction.
        # legacy_alter_table keeps RENAME from rewriting other tables' FK clauses,
        # so e.g. participants keeps referencing "people" (the rebuilt table).
        conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        conn.exec_driver_sql("PRAGMA legacy_alter_table=ON")
        old_columns: dict[str, list[str]] = {
            t: [c["name"] for c in inspect(conn).get_columns(t)] for t in stale
        }
        conn.exec_driver_sql("BEGIN")
        try:
            for table in stale:
                conn.exec_driver_sql(f"ALTER TABLE {table} RENAME TO {table}__legacy")
                # Named indexes stay attached to the renamed table and would clash
                # with the canonical ones create_all is about to make — drop them.
                for (idx,) in conn.exec_driver_sql(
                    "SELECT name FROM sqlite_master WHERE type='index' "
                    "AND tbl_name = ? AND name NOT LIKE 'sqlite_autoindex%'",
                    (f"{table}__legacy",),
                ).fetchall():
                    conn.exec_driver_sql(f'DROP INDEX "{idx}"')

            Base.metadata.create_all(conn)
            _ensure_columns(conn)

            placeholder_id = None
            if "accounts" in stale:
                n = conn.exec_driver_sql("SELECT COUNT(*) FROM accounts__legacy").scalar()
                if n:
                    placeholder_id = _ensure_placeholder_user(conn)

            # accounts first: the per-account backfills consult the accounts table.
            for table in sorted(stale, key=lambda t: t != "accounts"):
                _rebuild(conn, table, old_columns[table], placeholder_id)
                conn.exec_driver_sql(f"DROP TABLE {table}__legacy")
            conn.exec_driver_sql("COMMIT")
        except Exception:
            conn.exec_driver_sql("ROLLBACK")
            raise
        finally:
            conn.exec_driver_sql("PRAGMA legacy_alter_table=OFF")
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")


def migrate_vector_stores(engine: Engine, settings: Settings | None = None) -> None:
    """Split a legacy single-store vector index into per-account stores.

    Before the multi-user move every message/topic vector lived in one flat index
    at ``data/vectors/<name>.{ids.json,vec.npy}``. Search now reads per-account
    indexes at ``data/vectors/<account_id>/<name>.*``, so those legacy vectors are
    invisible — semantic search and RAG silently return nothing. This reads each
    flat index, partitions its ids by the account that owns the underlying row
    (via ``<table>.account_id``, backfilled by ``ensure_schema``), writes one
    per-account store, then renames the legacy files aside so it runs exactly once.

    Idempotent: once the flat files are renamed to ``*.migrated`` there is nothing
    left to detect, and a fresh multi-user install never writes flat files at all.
    Must run *after* ``ensure_schema`` (it depends on the ``account_id`` columns).
    """
    from email_agent.enrich.vectorstore import NumpyVectorStore

    settings = settings or get_settings()
    vector_dir = settings.vector_dir

    for name, prefix, table in _LEGACY_VECTOR_INDEXES:
        ids_path = vector_dir / f"{name}.ids.json"
        vec_path = vector_dir / f"{name}.vec.npy"
        if not (ids_path.exists() and vec_path.exists()):
            continue  # no flat index here (new install, or already migrated)

        ids: list[str] = json.loads(ids_path.read_text("utf-8"))
        matrix = np.load(vec_path)

        with engine.connect() as conn:
            owner = {
                int(row_id): int(account_id)
                for row_id, account_id in conn.exec_driver_sql(
                    f"SELECT id, account_id FROM {table}"  # noqa: S608 - table is a literal
                )
            }

        # Partition each vector under the account that owns its row.
        buckets: dict[int, tuple[list[str], list[np.ndarray]]] = {}
        for vid, vec in zip(ids, matrix, strict=False):
            if not vid.startswith(prefix):
                continue
            try:
                row_id = int(vid[len(prefix):])
            except ValueError:
                continue
            account_id = owner.get(row_id)
            if account_id is None:
                continue  # row was deleted -> drop the orphaned vector
            vids, vecs = buckets.setdefault(account_id, ([], []))
            vids.append(vid)
            vecs.append(vec)

        dim = int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else settings.embedding_dim
        for account_id, (vids, vecs) in buckets.items():
            store = NumpyVectorStore(path=settings.account_vector_dir(account_id) / name, dim=dim)
            store.add(vids, np.vstack(vecs))
            store.save()

        # Keep the originals as ``.migrated`` backups rather than deleting them.
        ids_path.rename(ids_path.parent / f"{ids_path.name}.migrated")
        vec_path.rename(vec_path.parent / f"{vec_path.name}.migrated")
