"""SQLite persistence (WAL mode, one connection per thread).

Tables
  idempotency      request_id -> stored response (spec 7.4: no duplicate delivery / duplicate events)
  events           moderation events (rejected / flagged / restricted), encrypted content + masked preview
  restrictions     chat-sending restrictions with full lifecycle (spec 5.2 - 5.4)
  audit_log        every admin action and every access to message content (spec 9, 10)
  rule_versions    versioned rule-sets with publish / rollback (spec 8)
  message_log      short-lived, content-free fingerprints for spam / split-number detection (spec 2.5)

For multi-host deployments replace this module with a PostgreSQL implementation of the same methods.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency (
    request_id TEXT PRIMARY KEY,
    sender_id TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    response_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_idem_created ON idempotency(created_at);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    request_id TEXT,
    message_id TEXT,
    sender_id TEXT NOT NULL,
    recipient_id TEXT,
    conversation_id TEXT,
    content_type TEXT NOT NULL,
    platform TEXT,
    decision TEXT NOT NULL,
    error_code TEXT,
    category TEXT,
    violation_type TEXT,
    severity TEXT,
    confidence REAL,
    reason_codes TEXT,
    all_violations TEXT,
    content_enc BLOB,
    content_masked TEXT,
    counted INTEGER NOT NULL DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1,
    requires_admin_review INTEGER NOT NULL DEFAULT 0,
    review_status TEXT NOT NULL DEFAULT 'none',
    reviewed_by TEXT,
    reviewed_at REAL,
    review_note TEXT,
    review_labels TEXT,
    restriction_id TEXT,
    rules_version TEXT,
    model_version TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_sender ON events(sender_id, created_at);
CREATE INDEX IF NOT EXISTS ix_events_created ON events(created_at);
CREATE INDEX IF NOT EXISTS ix_events_review ON events(review_status, requires_admin_review);
CREATE INDEX IF NOT EXISTS ix_events_category ON events(category, created_at);

CREATE TABLE IF NOT EXISTS restrictions (
    restriction_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    recipient_id TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    category TEXT,
    triggering_event_ids TEXT,
    created_by TEXT NOT NULL,
    starts_at REAL NOT NULL,
    expires_at REAL,
    ended_at REAL,
    ended_by TEXT,
    end_reason TEXT,
    requires_admin_review INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_restr_user ON restrictions(user_id, status);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    details TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_audit_created ON audit_log(created_at);

CREATE TABLE IF NOT EXISTS rule_versions (
    version TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    rules_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    published_at REAL,
    published_by TEXT,
    effective_from REAL,
    validation_report TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS message_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_id TEXT NOT NULL,
    recipient_id TEXT,
    conversation_id TEXT,
    fp_hash TEXT NOT NULL,
    simhash INTEGER NOT NULL,
    length INTEGER NOT NULL,
    digits TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_msglog_sender ON message_log(sender_id, created_at);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


class Database:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock()
        self._conn().executescript(SCHEMA)  # executescript manages its own transaction

    # -------------------------------------------------------------------------------------------- connections
    def _conn(self) -> sqlite3.Connection:
        if self.path == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                self._memory_conn.row_factory = sqlite3.Row
            return self._memory_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Transaction; ``immediate=True`` takes the write lock up-front (used for escalation counting)."""
        lock = self._memory_lock if self.path == ":memory:" else _NullLock()
        with lock:
            c = self._conn()
            if c.in_transaction:  # nested use -> join outer transaction
                yield c
                return
            c.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield c
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        lock = self._memory_lock if self.path == ":memory:" else _NullLock()
        with lock:
            return [dict(r) for r in self._conn().execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple | list = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: tuple | list = ()) -> int:
        with self.tx() as c:
            return c.execute(sql, params).rowcount

    # -------------------------------------------------------------------------------------------- idempotency
    def get_idempotent(self, request_id: str) -> dict | None:
        return self.query_one("SELECT * FROM idempotency WHERE request_id=?", (request_id,))

    def save_idempotent(self, request_id: str, sender_id: str, text_hash: str, status_code: int, response: dict) -> bool:
        """Returns False if another worker stored this request_id first."""
        try:
            with self.tx() as c:
                c.execute("INSERT INTO idempotency VALUES (?,?,?,?,?,?)",
                          (request_id, sender_id, text_hash, status_code, json.dumps(response), time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    # -------------------------------------------------------------------------------------------- events
    def insert_event(self, ev: dict[str, Any], conn: sqlite3.Connection | None = None) -> None:
        cols = ",".join(ev.keys())
        qs = ",".join("?" for _ in ev)
        vals = [json.dumps(v) if isinstance(v, (list, dict)) else v for v in ev.values()]
        if conn is not None:
            conn.execute(f"INSERT INTO events ({cols}) VALUES ({qs})", vals)
        else:
            with self.tx() as c:
                c.execute(f"INSERT INTO events ({cols}) VALUES ({qs})", vals)

    # -------------------------------------------------------------------------------------------- audit
    def audit(self, actor: str, role: str, action: str, target_type: str | None = None, target_id: str | None = None,
              details: dict | None = None, conn: sqlite3.Connection | None = None) -> None:
        row = (new_id("aud"), actor, role, action, target_type, target_id, json.dumps(details or {}), time.time())
        if conn is not None:
            conn.execute("INSERT INTO audit_log VALUES (?,?,?,?,?,?,?,?)", row)
        else:
            with self.tx() as c:
                c.execute("INSERT INTO audit_log VALUES (?,?,?,?,?,?,?,?)", row)

    # -------------------------------------------------------------------------------------------- retention
    def purge(self, content_retention_days: int, message_log_hours: int, idempotency_days: int = 7) -> dict:
        now = time.time()
        with self.tx() as c:
            a = c.execute("UPDATE events SET content_enc=NULL WHERE content_enc IS NOT NULL AND created_at < ?",
                          (now - content_retention_days * 86400,)).rowcount
            b = c.execute("DELETE FROM message_log WHERE created_at < ?", (now - message_log_hours * 3600,)).rowcount
            d = c.execute("DELETE FROM idempotency WHERE created_at < ?", (now - idempotency_days * 86400,)).rowcount
        return {"event_content_purged": a, "message_log_deleted": b, "idempotency_deleted": d}


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
