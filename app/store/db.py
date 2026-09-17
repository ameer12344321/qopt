"""sqlite3 access: connection-per-call, WAL, busy_timeout, migrations.

Every repository function opens a fresh connection via ``connect()`` (safe
across threads; SQLite serializes writers, WAL keeps readers unblocked) and
closes it before returning.  ``migrate()`` runs the versioned inline-DDL
migration runner creating the SPEC section 8.1 schema; it is idempotent.

All functions accept an optional ``db_path``; when omitted they use
``get_settings().db_path``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from app.config import get_settings

BUSY_TIMEOUT_MS = 5000

TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")


def utcnow_iso() -> str:
    """Sortable UTC timestamp: YYYY-MM-DDTHH:MM:SS.mmmZ."""
    return (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    )


def resolve_db_path(db_path: Optional[str] = None) -> str:
    return db_path if db_path is not None else get_settings().db_path


def connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a new connection: WAL journal, 5s busy timeout, FK enforcement,
    Row factory, autocommit mode (transactions are managed explicitly with
    BEGIN IMMEDIATE where atomicity matters)."""
    conn = sqlite3.connect(
        resolve_db_path(db_path),
        timeout=BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,  # autocommit; explicit BEGIN where needed
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


# --- versioned inline DDL migrations (SPEC section 8.1) --------------------

MIGRATIONS: list[tuple[int, list[str]]] = [
    (
        1,
        [
            """
            CREATE TABLE IF NOT EXISTS tenants (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                tier        TEXT NOT NULL DEFAULT 'enterprise',
                disabled    INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                id          TEXT PRIMARY KEY,
                tenant_id   TEXT NOT NULL REFERENCES tenants(id),
                key_hash    TEXT NOT NULL UNIQUE,
                created_at  TEXT NOT NULL,
                revoked_at  TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id                  TEXT PRIMARY KEY,
                tenant_id           TEXT NOT NULL REFERENCES tenants(id),
                status              TEXT NOT NULL DEFAULT 'queued',
                stage               TEXT,
                problem_type        TEXT,
                request_json        TEXT,
                ir_json             TEXT,
                artifacts_json      TEXT,
                result_json         TEXT,
                error_json          TEXT,
                stage_timings_json  TEXT,
                prompt_version      TEXT,
                seed                INTEGER,
                attempts            INTEGER NOT NULL DEFAULT 0,
                cancel_requested    INTEGER NOT NULL DEFAULT 0,
                created_at          TEXT NOT NULL,
                started_at          TEXT,
                finished_at         TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_jobs_tenant_created"
            " ON jobs(tenant_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)",
            """
            CREATE TABLE IF NOT EXISTS usage_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id   TEXT NOT NULL,
                job_id      TEXT,
                metric      TEXT NOT NULL,
                qty         REAL NOT NULL,
                created_at  TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_usage_tenant_created"
            " ON usage_events(tenant_id, created_at)",
        ],
    ),
    (
        # Plans/tiers were removed: every tenant gets every feature, so the
        # column that recorded a plan has no reader left.  Dropped rather than
        # left dangling so a future reader cannot resurrect gating from a
        # stale value.  ALTER TABLE ... DROP COLUMN needs SQLite >= 3.35
        # (Python 3.10 ships 3.37+); migration 1 is left verbatim so already
        # migrated databases converge on the same shape as fresh ones.
        2,
        [
            "ALTER TABLE tenants DROP COLUMN tier",
        ],
    ),
    (
        # Remote intake (SPEC section 5 "Datasets").  A dataset is an uploaded
        # blob on disk plus the profile the server read out of it; the row
        # never holds the bytes, only where they are and what shape they have.
        # ``status`` is the upload state machine:
        #   uploading -> ready   (complete succeeded, profile written)
        #             -> failed  (complete found the blob unusable)
        # An 'uploading' row past ``expires_at`` is reclaimable.
        3,
        [
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id              TEXT PRIMARY KEY,
                tenant_id       TEXT NOT NULL REFERENCES tenants(id),
                filename        TEXT NOT NULL,
                content_type    TEXT,
                kind            TEXT,
                status          TEXT NOT NULL DEFAULT 'uploading',
                size_bytes      INTEGER NOT NULL DEFAULT 0,
                declared_bytes  INTEGER,
                sha256          TEXT,
                blob_path       TEXT NOT NULL,
                profile_json    TEXT,
                error_json      TEXT,
                created_at      TEXT NOT NULL,
                completed_at    TEXT,
                expires_at      TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_datasets_tenant_created"
            " ON datasets(tenant_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_datasets_status ON datasets(status)",
        ],
    ),
]


def migrate(db_path: Optional[str] = None) -> int:
    """Apply all pending migrations; returns the resulting schema version.
    Idempotent: already-applied versions are skipped."""
    conn = connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version     INTEGER PRIMARY KEY,
                applied_at  TEXT NOT NULL
            )
            """
        )
        current = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
        ).fetchone()["v"]
        for version, statements in MIGRATIONS:
            if version <= current:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                for ddl in statements:
                    conn.execute(ddl)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, utcnow_iso()),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            current = version
        return int(current)
    finally:
        conn.close()


def schema_version(db_path: Optional[str] = None) -> int:
    """Current applied schema version (0 when never migrated)."""
    conn = connect(db_path)
    try:
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"])
        except sqlite3.OperationalError:
            return 0
    finally:
        conn.close()
