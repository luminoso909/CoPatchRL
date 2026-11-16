"""SQLite metadata and durable idempotency claims; event JSONL remains authoritative."""

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def validate_identifier(value: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError("identifier must contain 1-128 safe ASCII characters")
    return value


def canonical_json(value: Any) -> bytes:
    """Reject non-finite values and preserve UTF-8 text in the persisted representation."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def private_directory(path: Path) -> None:
    if path.is_symlink():
        raise ValueError("storage directory must not be a symlink")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)


def sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class StateDB:
    """Each operation owns a connection, allowing threads and processes to share the DB."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        private_directory(self.path.parent)
        if self.path.is_symlink():
            raise ValueError("state database must not be a symlink")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with self._transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ValueError(f"unsupported state schema version: {version}")
            self._migrate(db)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except (Exception, KeyboardInterrupt):
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        statements = [
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL,
                policy_version TEXT NOT NULL, created_at REAL NOT NULL, closed_at REAL)""",
            """CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, parent_id TEXT,
                role TEXT NOT NULL, status TEXT NOT NULL,
                FOREIGN KEY(episode_id) REFERENCES episodes(episode_id))""",
            """CREATE TABLE IF NOT EXISTS event_index (
                event_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, session_id TEXT,
                sequence INTEGER NOT NULL, jsonl_file TEXT NOT NULL, offset INTEGER NOT NULL,
                checksum TEXT NOT NULL, UNIQUE(episode_id, sequence),
                FOREIGN KEY(episode_id) REFERENCES episodes(episode_id))""",
            """CREATE TABLE IF NOT EXISTS asset_registry (
                asset_id TEXT PRIMARY KEY, revision TEXT NOT NULL, checksum TEXT NOT NULL,
                logical_path TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)""",
        ]
        for statement in statements:
            db.execute(statement)
        db.execute(
            "INSERT OR IGNORE INTO schema_migrations VALUES (?, ?)", (SCHEMA_VERSION, time.time())
        )
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def claim_run(self, run_id: str, fingerprint: str) -> bool:
        """Claim once; an interrupted running claim is never silently executed again."""
        validate_identifier(run_id)
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("request fingerprint must be nonempty")
        with self._transaction() as db:
            previous = db.execute(
                "SELECT fingerprint FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if previous:
                if previous["fingerprint"] != fingerprint:
                    raise ValueError("run_id already belongs to a different request")
                return False
            now = time.time()
            db.execute(
                "INSERT INTO runs VALUES (?, ?, 'running', NULL, NULL, ?, ?)",
                (run_id, fingerprint, now, now),
            )
        return True

    def finish_run(self, run_id: str, result: dict[str, Any], *, resumed: bool = False) -> None:
        encoded = canonical_json(result).decode("utf-8")
        self._finish(run_id, "completed", encoded, None, allow_paused=resumed)

    def fail_run(self, run_id: str, error: str) -> None:
        if not isinstance(error, str) or not error:
            raise ValueError("failure must have a safe nonempty description")
        self._finish(run_id, "failed", None, error)

    def _finish(
        self,
        run_id: str,
        status: str,
        result: str | None,
        error: str | None,
        *,
        allow_paused: bool = False,
    ) -> None:
        validate_identifier(run_id)
        with self._transaction() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            if row["status"] != "running":
                if (row["status"], row["result"], row["error"]) == (status, result, error):
                    return
                paused = canonical_json({"episode_id": run_id, "paused": True}).decode()
                if not (
                    allow_paused
                    and row["status"] == status == "completed"
                    and row["result"] == paused
                    and row["error"] is None
                ):
                    raise ValueError("run already has a different terminal result")
            db.execute(
                "UPDATE runs SET status=?, result=?, error=?, updated_at=? WHERE run_id=?",
                (status, result, error, time.time(), run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        validate_identifier(run_id)
        with self._transaction() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result["result"]) if result["result"] is not None else None
        return result

    def register_asset(
        self, asset_id: str, revision: str, checksum: str, logical_path: str
    ) -> None:
        validate_identifier(asset_id)
        path = Path(logical_path)
        if not revision or not checksum or path.is_absolute() or ".." in path.parts:
            raise ValueError("asset requires a revision, checksum and relative logical path")
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO asset_registry VALUES (?, ?, ?, ?)",
                (asset_id, revision, checksum, logical_path),
            )

    def index_event(self, event: dict[str, Any], jsonl_file: str, offset: int) -> None:
        with self._transaction() as db:
            self._index_event(db, event, jsonl_file, offset)

    def validate_session(self, episode_id: str, session_id: str) -> None:
        """Reject accidental session reuse before a new event is made durable."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT episode_id FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if row and row["episode_id"] != episode_id:
                raise ValueError("session_id belongs to a different episode")

    def replace_event_index(self, records: Sequence[tuple[dict[str, Any], str, int]]) -> None:
        """Rebuild event-derived tables atomically; retain run claims and registered assets."""
        with self._transaction() as db:
            db.execute("DELETE FROM event_index")
            db.execute("DELETE FROM sessions")
            db.execute("DELETE FROM episodes")
            for event, jsonl_file, offset in records:
                self._index_event(db, event, jsonl_file, offset)

    @staticmethod
    def _index_event(
        db: sqlite3.Connection, event: dict[str, Any], jsonl_file: str, offset: int
    ) -> None:
        episode_id = event["episode_id"]
        timestamp = event["timestamp"]
        db.execute(
            "INSERT OR IGNORE INTO episodes VALUES (?, ?, 'running', ?, ?, NULL)",
            (episode_id, event.get("task_id", ""), event.get("policy_version", ""), timestamp),
        )
        if event["kind"] == "episode_start":
            db.execute(
                "UPDATE episodes SET task_id=?, policy_version=? WHERE episode_id=?",
                (event.get("task_id", ""), event.get("policy_version", ""), episode_id),
            )
        elif event["kind"] == "episode_end":
            db.execute(
                "UPDATE episodes SET status=?, closed_at=? WHERE episode_id=?",
                (event.get("status", event.get("ended_by", "ended")), timestamp, episode_id),
            )
        session_id = event.get("session_id")
        if session_id is not None:
            validate_identifier(session_id)
            existing = db.execute(
                "SELECT episode_id FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if existing and existing["episode_id"] != episode_id:
                raise ValueError("session_id belongs to a different episode")
            db.execute(
                "INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?, 'running')",
                (
                    session_id,
                    episode_id,
                    event.get("parent_id"),
                    event.get("role", event.get("actor_role", "")),
                ),
            )
            if event["kind"] == "session_end":
                db.execute(
                    "UPDATE sessions SET status=? WHERE session_id=?",
                    (event.get("status", "closed"), session_id),
                )
        db.execute(
            "INSERT OR IGNORE INTO event_index VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event["event_id"],
                episode_id,
                session_id,
                event["sequence"],
                jsonl_file,
                offset,
                event["checksum"],
            ),
        )
