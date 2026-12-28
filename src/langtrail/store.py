# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""SQLite storage: schema, batched writes, and read queries.

One file, WAL mode. Run creates and updates are upserts keyed by run id, so a
create and its later update always end up as a single row.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import sqlite3
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    dataset_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    start_time TEXT,
    end_time TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    name TEXT,
    kind TEXT,
    start_time TEXT,
    end_time TEXT,
    inputs TEXT,
    outputs TEXT,
    error TEXT,
    events TEXT,
    tags TEXT,
    extra TEXT,
    spec TEXT,
    example_id TEXT,
    parent_id TEXT,
    trace_id TEXT,
    order_key TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_creation_tokens INTEGER,
    provider TEXT,
    model TEXT
);
CREATE INDEX IF NOT EXISTS runs_trace ON runs (trace_id, order_key);
CREATE INDEX IF NOT EXISTS runs_project ON runs (project_id, start_time);
CREATE INDEX IF NOT EXISTS runs_parent ON runs (parent_id);
CREATE INDEX IF NOT EXISTS runs_example ON runs (example_id);
CREATE TABLE IF NOT EXISTS attachments (
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    mime_type TEXT,
    data BLOB,
    PRIMARY KEY (run_id, name)
);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    run_id TEXT,
    trace_id TEXT,
    project_id TEXT,
    key TEXT NOT NULL,
    score REAL,
    value TEXT,
    comment TEXT,
    correction TEXT,
    source_type TEXT,
    source_info TEXT,
    source_run_id TEXT,
    feedback_config TEXT,
    comparative_assessment_id TEXT,
    feedback_group_id TEXT,
    extra TEXT,
    error INTEGER NOT NULL DEFAULT 0,
    created_at TEXT,
    modified_at TEXT
);
CREATE INDEX IF NOT EXISTS feedback_run ON feedback (run_id);
CREATE INDEX IF NOT EXISTS feedback_project ON feedback (project_id);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    data_type TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT,
    modified_at TEXT
);
CREATE TABLE IF NOT EXISTS examples (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    inputs TEXT,
    outputs TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    source_run_id TEXT,
    created_at TEXT,
    modified_at TEXT
);
CREATE INDEX IF NOT EXISTS examples_dataset ON examples (dataset_id, created_at);
"""

# Records waiting to be sent to a collector. The table is only created when a
# ledger is given an endpoint, so a local-only database never contains it.
_OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    op TEXT NOT NULL
);
"""

_LEASE_KEY = "outbox_lease"

# (connection, op kind, payload) -> the text to queue for the collector, or None to skip.
OutboxEncoder = Callable[[sqlite3.Connection, str, Any], Optional[str]]

RUN_COLUMNS = (
    "id",
    "project_id",
    "name",
    "kind",
    "start_time",
    "end_time",
    "inputs",
    "outputs",
    "error",
    "events",
    "tags",
    "extra",
    "spec",
    "example_id",
    "parent_id",
    "trace_id",
    "order_key",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "provider",
    "model",
)

FEEDBACK_COLUMNS = (
    "id",
    "run_id",
    "trace_id",
    "project_id",
    "key",
    "score",
    "value",
    "comment",
    "correction",
    "source_type",
    "source_info",
    "source_run_id",
    "feedback_config",
    "comparative_assessment_id",
    "feedback_group_id",
    "extra",
    "error",
    "created_at",
    "modified_at",
)

_UPDATABLE = [c for c in RUN_COLUMNS if c not in ("id", "project_id")]

_UPSERT_RUN = (
    f"INSERT INTO runs ({', '.join(RUN_COLUMNS)}) VALUES ({', '.join('?' for _ in RUN_COLUMNS)}) "
    "ON CONFLICT(id) DO UPDATE SET "
    + ", ".join(f"{c} = COALESCE(excluded.{c}, runs.{c})" for c in _UPDATABLE)
    + ", project_id = COALESCE(runs.project_id, excluded.project_id)"
)

_UPDATE_RUN = (
    "UPDATE runs SET " + ", ".join(f"{c} = COALESCE(?, {c})" for c in _UPDATABLE) + " WHERE id = ?"
)

_UPSERT_FEEDBACK = (
    f"INSERT OR REPLACE INTO feedback ({', '.join(FEEDBACK_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in FEEDBACK_COLUMNS)})"
)


def now_iso() -> str:
    return iso(dt.datetime.now(dt.timezone.utc))


def iso(value: Optional[dt.datetime]) -> Optional[str]:
    """Uniform, lexically sortable UTC timestamp text."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc).isoformat(timespec="microseconds")


def like_pattern(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class Store:
    """A langtrail SQLite database file."""

    def __init__(self, path: os.PathLike | str) -> None:
        self.path = Path(path).expanduser()
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False
        self._ensure_schema()

    # ------------------------------------------------------------ connection
    def _ensure_schema(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            if str(self.path) != ":memory:":
                self.path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if self.path.parent == Path.home() / ".langtrail":
                        os.chmod(self.path.parent, 0o700)
                except OSError:
                    pass
            is_new = str(self.path) != ":memory:" and not self.path.exists()
            if is_new:
                self._create_private()
            conn = self.connect()
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            if is_new:
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
            if str(self.path) != ":memory:":
                self._restrict_side_files()
            self._initialized = True

    def _create_private(self) -> None:
        """Create the database file for its owner only, before SQLite opens it.

        SQLite gives its side files (``-wal``, ``-shm``) the permissions the
        database has at the moment it creates them. They hold the newest
        records in full, so the database must already be private by then:
        tightening it afterwards leaves them open to whoever could read a new
        file. An empty file is a valid empty database.
        """
        try:
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except OSError:
            pass  # another process created it first, or sqlite3 will report why it cannot be

    def _restrict_side_files(self) -> None:
        """Take away from ``-wal`` and ``-shm`` any access the database itself does not give.

        For side files left behind by a version that tightened the database
        only after SQLite had created them, or by a process that was killed.
        Access is only ever removed here, never added.
        """
        try:
            allowed = stat.S_IMODE(os.stat(self.path).st_mode)
        except OSError:
            return
        for suffix in ("-wal", "-shm"):
            side = self.path.with_name(self.path.name + suffix)
            try:
                current = stat.S_IMODE(os.stat(side).st_mode)
                if current & ~allowed:
                    os.chmod(side, current & allowed)
            except OSError:
                pass  # not there, or not ours to change

    def connect(self) -> sqlite3.Connection:
        """A connection for the calling thread (created on first use)."""
        conn = getattr(self._local, "conn", None)
        if conn is None or getattr(self._local, "pid", None) != os.getpid():
            # (A connection inherited through fork() belongs to the parent; SQLite
            # connections must not be shared across processes, so open our own.)
            conn = sqlite3.connect(str(self.path), timeout=30, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
            self._local.pid = os.getpid()
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        return [dict(row) for row in self.connect().execute(sql, tuple(params)).fetchall()]

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> Optional[dict]:
        row = self.connect().execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def execute(self, sql: str, params: Iterable[Any] = ()) -> int:
        conn = self.connect()
        cur = conn.execute(sql, tuple(params))
        return cur.rowcount

    def transaction(self) -> "_Transaction":
        return _Transaction(self.connect())

    # ---------------------------------------------------------------- writes
    def project_id_for(self, conn: sqlite3.Connection, name: str) -> str:
        row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
        if row is not None:
            return row[0]
        project_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO projects (id, name, metadata, start_time) VALUES (?, ?, '{}', ?)",
            (project_id, name, now_iso()),
        )
        return project_id

    def write_batch(self, ops: list[tuple[str, Any]], outbox: Optional[OutboxEncoder] = None) -> None:
        """Apply queued operations in one transaction.

        With ``outbox``, each operation that was stored is also queued for the
        collector in the same transaction, so the two can never disagree.
        """
        conn = self.connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            for kind, payload in ops:
                stored = self.apply(conn, kind, payload)
                if outbox is not None and stored:
                    text = outbox(conn, kind, payload)
                    if text is not None:
                        conn.execute("INSERT INTO outbox (created_at, op) VALUES (?, ?)", (now_iso(), text))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def apply(self, conn: sqlite3.Connection, kind: str, payload: Any) -> bool:
        """Apply one operation on ``conn``, inside the caller's transaction. Returns whether it was stored."""
        if kind == "run_create":
            return self._write_run_create(conn, payload)
        if kind == "run_update":
            return self._write_run_update(conn, payload)
        if kind == "feedback":
            conn.execute(_UPSERT_FEEDBACK, [payload.get(c) for c in FEEDBACK_COLUMNS])
            return True
        raise ValueError(f"unknown op {kind}")  # pragma: no cover - programming error

    def _write_run_create(self, conn: sqlite3.Connection, payload: dict) -> bool:
        row = dict(payload["row"])
        row["project_id"] = self.project_id_for(conn, payload["project"])
        conn.execute(_UPSERT_RUN, [row.get(c) for c in RUN_COLUMNS])
        self._write_attachments(conn, row["id"], payload.get("attachments"))
        return True

    def _write_run_update(self, conn: sqlite3.Connection, payload: dict) -> bool:
        row = payload["row"]
        cur = conn.execute(_UPDATE_RUN, [row.get(c) for c in _UPDATABLE] + [row["id"]])
        if cur.rowcount == 0:
            logger.debug("Dropping update for run %s: no create record was stored", row["id"])
            return False
        self._write_attachments(conn, row["id"], payload.get("attachments"))
        return True

    @staticmethod
    def _write_attachments(conn: sqlite3.Connection, run_id: str, attachments: Optional[list]) -> None:
        for name, mime_type, data in attachments or ():
            conn.execute(
                "INSERT OR REPLACE INTO attachments (run_id, name, mime_type, data) VALUES (?, ?, ?, ?)",
                (run_id, name, mime_type, sqlite3.Binary(data)),
            )

    # ---------------------------------------------------------------- outbox
    def enable_outbox(self) -> None:
        """Create the outbox table (only called when a collector endpoint is set)."""
        self.connect().executescript(_OUTBOX_SCHEMA)

    def has_outbox(self) -> bool:
        return self.query_one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'outbox'") is not None

    def outbox_count(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS n FROM outbox")
        return int(row["n"]) if row else 0

    def outbox_peek(self, max_ops: int, max_bytes: int) -> list[tuple[int, str]]:
        """The oldest queued operations, in order, up to ``max_ops`` and about ``max_bytes``.

        Always returns at least one row when the outbox is not empty, so one
        oversized record cannot block the queue.
        """
        out: list[tuple[int, str]] = []
        size = 0
        cur = self.connect().execute("SELECT seq, op FROM outbox ORDER BY seq LIMIT ?", (int(max_ops),))
        for seq, op in cur:
            if out and size + len(op) > max_bytes:
                break
            out.append((int(seq), op))
            size += len(op)
        cur.close()
        return out

    def outbox_delete(self, seqs: Iterable[int]) -> None:
        seqs = list(seqs)
        if not seqs:
            return
        with self.transaction() as conn:
            for i in range(0, len(seqs), 500):
                chunk = seqs[i : i + 500]
                conn.execute(f"DELETE FROM outbox WHERE seq IN ({','.join('?' for _ in chunk)})", chunk)

    def lease_acquire(self, owner: str, ttl: float) -> bool:
        """Take or renew the right to send this database's outbox.

        Only one sender at a time holds it, across threads and processes, so
        records reach the collector in the order they were written. A holder
        that dies loses the lease after ``ttl`` seconds.
        """
        now = time.time()
        with self.transaction() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (_LEASE_KEY,)).fetchone()
            if row is not None and row[0]:
                holder, _, expires = str(row[0]).partition("|")
                try:
                    live = float(expires) > now
                except ValueError:
                    live = False
                if live and holder != owner:
                    return False
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (_LEASE_KEY, f"{owner}|{now + ttl!r}"),
            )
        return True

    def lease_release(self, owner: str) -> None:
        self.execute("DELETE FROM meta WHERE key = ? AND value LIKE ?", (_LEASE_KEY, owner + "|%"))

    # ----------------------------------------------------------------- reads
    def project_summaries(self) -> list[dict]:
        return self.query(
            """
            SELECT p.id, p.name, p.description, p.dataset_id, p.metadata,
                   p.start_time AS created_at,
                   COUNT(r.id) AS run_count,
                   COUNT(DISTINCT r.trace_id) AS trace_count,
                   COALESCE(SUM(r.error IS NOT NULL), 0) AS error_count,
                   COALESCE(SUM(CASE WHEN r.kind = 'llm' THEN r.input_tokens END), 0) AS input_tokens,
                   COALESCE(SUM(CASE WHEN r.kind = 'llm' THEN r.output_tokens END), 0) AS output_tokens,
                   COALESCE(SUM(CASE WHEN r.kind = 'llm' THEN r.total_tokens END), 0) AS total_tokens,
                   COALESCE(SUM(CASE WHEN r.kind = 'llm' THEN r.cache_read_tokens END), 0) AS cache_read_tokens,
                   COALESCE(SUM(CASE WHEN r.kind = 'llm' THEN r.cache_creation_tokens END), 0)
                       AS cache_creation_tokens,
                   MIN(r.start_time) AS first_start,
                   MAX(r.start_time) AS last_start
            FROM projects p LEFT JOIN runs r ON r.project_id = p.id
            GROUP BY p.id
            ORDER BY COALESCE(MAX(r.start_time), p.start_time) DESC
            """
        )

    def list_traces(
        self,
        project_id: str,
        *,
        name: Optional[str] = None,
        tag: Optional[str] = None,
        errors_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        where = [
            "r.project_id = ?",
            "(r.parent_id IS NULL OR NOT EXISTS (SELECT 1 FROM runs pr WHERE pr.id = r.parent_id))",
        ]
        params: list[Any] = [project_id, project_id]
        if name:
            where.append("r.name LIKE ? ESCAPE '\\'")
            params.append(like_pattern(name))
        if tag:
            where.append("EXISTS (SELECT 1 FROM json_each(r.tags) WHERE json_each.value = ?)")
            params.append(tag)
        if errors_only:
            where.append("agg.error_count > 0")
        sql = f"""
            SELECT r.*, agg.run_count, agg.error_count, agg.trace_tokens, agg.last_end
            FROM runs r
            JOIN (
                SELECT trace_id, COUNT(*) AS run_count,
                       SUM(error IS NOT NULL) AS error_count,
                       COALESCE(SUM(CASE WHEN kind = 'llm' THEN total_tokens END), 0) AS trace_tokens,
                       MAX(end_time) AS last_end
                FROM runs WHERE project_id = ? GROUP BY trace_id
            ) agg ON agg.trace_id = r.trace_id
            WHERE {' AND '.join(where)}
            ORDER BY r.start_time DESC
            LIMIT ? OFFSET ?
        """
        # params[0] fills the aggregate subquery, params[1] the outer project filter.
        return self.query(sql, params + [int(limit), int(offset)])

    def trace_runs(self, trace_id: str) -> list[dict]:
        return self.query(
            """
            SELECT r.*, p.name AS project FROM runs r
            LEFT JOIN projects p ON p.id = r.project_id
            WHERE r.trace_id = ? ORDER BY r.order_key
            """,
            (trace_id,),
        )

    def run_row(self, run_id: str) -> Optional[dict]:
        return self.query_one(
            "SELECT r.*, p.name AS project FROM runs r LEFT JOIN projects p ON p.id = r.project_id "
            "WHERE r.id = ?",
            (run_id,),
        )

    def feedback_for_runs(self, run_ids: list[str]) -> list[dict]:
        if not run_ids:
            return []
        out: list[dict] = []
        for i in range(0, len(run_ids), 500):
            chunk = run_ids[i : i + 500]
            out += self.query(
                f"SELECT * FROM feedback WHERE run_id IN ({','.join('?' for _ in chunk)}) ORDER BY created_at",
                chunk,
            )
        return out

    def attachments_for_runs(self, run_ids: list[str]) -> list[dict]:
        if not run_ids:
            return []
        return self.query(
            f"SELECT run_id, name, mime_type, length(data) AS size FROM attachments "
            f"WHERE run_id IN ({','.join('?' for _ in run_ids)}) ORDER BY name",
            run_ids,
        )

    def dataset_summaries(self) -> list[dict]:
        return self.query(
            """
            SELECT d.*, (SELECT COUNT(*) FROM examples e WHERE e.dataset_id = d.id) AS example_count,
                   (SELECT COUNT(*) FROM projects p WHERE p.dataset_id = d.id) AS assessment_count
            FROM datasets d ORDER BY d.created_at DESC
            """
        )

    def assessment_scores(self, project_id: str) -> list[dict]:
        """Per-key feedback averages over an assessment's runs plus assessment-level feedback."""
        return self.query(
            """
            SELECT key, AVG(score) AS avg_score, COUNT(score) AS n_scored, COUNT(*) AS n,
                   SUM(error) AS n_errors, 'row' AS level
            FROM feedback WHERE run_id IN (SELECT id FROM runs WHERE project_id = ?)
            GROUP BY key
            UNION ALL
            SELECT key, AVG(score), COUNT(score), COUNT(*), SUM(error), 'summary'
            FROM feedback WHERE project_id = ? AND run_id IS NULL
            GROUP BY key
            ORDER BY level DESC, key
            """,
            (project_id, project_id),
        )

    def assessment_rows(self, project_id: str) -> list[dict]:
        return self.query(
            """
            SELECT r.*, e.inputs AS example_inputs, e.outputs AS example_outputs
            FROM runs r LEFT JOIN examples e ON e.id = r.example_id
            WHERE r.project_id = ? AND r.example_id IS NOT NULL
            ORDER BY e.created_at, r.start_time
            """,
            (project_id,),
        )


class _Transaction:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.conn.execute("ROLLBACK" if exc_type else "COMMIT")
