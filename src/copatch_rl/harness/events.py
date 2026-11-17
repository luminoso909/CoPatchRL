"""Checksummed append-only episode events and a rebuildable SQLite index.

The append is durable before its SQLite index update. A crash between them is
repaired by ``rebuild_index``. A non-newline-terminated tail is quarantined;
malformed complete records or broken sequence/checksum chains stop recovery.
"""

import hashlib
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from copatch_rl.harness.state_db import (
    StateDB,
    canonical_json,
    private_directory,
    sync_directory,
    validate_identifier,
)

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_RESERVED = {
    "schema_version",
    "event_id",
    "episode_id",
    "kind",
    "sequence",
    "timestamp",
    "checksum",
    "previous_checksum",
}


class EventCorruptionError(ValueError):
    """A complete record failed integrity validation; caller must retain the evidence."""


@contextmanager
def storage_lock(path: Path) -> Iterator[None]:
    """Advisory host lock for cooperative writers, across instances and processes."""
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.setdefault(key, threading.RLock())
    with lock:
        if path.is_symlink():
            raise ValueError("storage lock must not be a symlink")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class EventStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        private_directory(self.root)
        self.traces = self.root / "traces"
        private_directory(self.traces)
        self.db = StateDB(self.root / "state.sqlite3")
        self.lock_path = self.root / ".events.lock"

    def append(self, episode_id: str, kind: str, **payload: Any) -> dict[str, Any]:
        validate_identifier(episode_id)
        if not isinstance(kind, str) or not kind:
            raise ValueError("event kind must be nonempty")
        if _RESERVED.intersection(payload):
            raise ValueError("payload cannot replace event envelope fields")
        if "session_id" in payload and payload["session_id"] is not None:
            validate_identifier(payload["session_id"])
        for name in ("task_id", "policy_version", "role", "actor_role", "status", "ended_by"):
            if name in payload and not isinstance(payload[name], str):
                raise ValueError(f"{name} metadata must be a string")
        if payload.get("parent_id") is not None:
            validate_identifier(payload["parent_id"])
        # Serialize before any side effect to reject unsupported objects and NaN.
        canonical_json(payload)
        with storage_lock(self.lock_path):
            if payload.get("session_id") is not None:
                self.db.validate_session(episode_id, payload["session_id"])
            previous = self._read_locked(episode_id)
            event = {
                **payload,
                "schema_version": 1,
                "event_id": uuid.uuid4().hex,
                "episode_id": episode_id,
                "kind": kind,
                "sequence": len(previous),
                "timestamp": time.time(),
                "previous_checksum": previous[-1][0]["checksum"] if previous else "",
            }
            event["checksum"] = hashlib.sha256(canonical_json(event)).hexdigest()
            path = self._path(episode_id)
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            try:
                offset = os.lseek(fd, 0, os.SEEK_END)
                line = canonical_json(event) + b"\n"
                with os.fdopen(fd, "ab", closefd=False) as stream:
                    stream.write(line)
                    stream.flush()
                    os.fsync(stream.fileno())
            finally:
                os.close(fd)
            sync_directory(self.traces)
            # Reindex earlier durable events too, repairing an interrupted prior index write.
            for old_event, old_offset in previous:
                self.db.index_event(old_event, path.name, old_offset)
            self.db.index_event(event, path.name, offset)
            return event

    def read(self, episode_id: str) -> list[dict[str, Any]]:
        validate_identifier(episode_id)
        with storage_lock(self.lock_path):
            return [event for event, _ in self._read_locked(episode_id)]

    def list_episode_ids(self) -> list[str]:
        with storage_lock(self.lock_path):
            return self._episode_ids_locked()

    def rebuild_index(self) -> None:
        with storage_lock(self.lock_path):
            records = []
            event_ids: set[str] = set()
            for episode_id in self._episode_ids_locked():
                for event, offset in self._read_locked(episode_id):
                    if event["event_id"] in event_ids:
                        raise EventCorruptionError("duplicate event_id across episodes")
                    event_ids.add(event["event_id"])
                    records.append((event, self._path(episode_id).name, offset))
            self.db.replace_event_index(records)

    def _episode_ids_locked(self) -> list[str]:
        return sorted(validate_identifier(path.stem) for path in self.traces.glob("*.jsonl"))

    def _path(self, episode_id: str) -> Path:
        path = self.traces / f"{validate_identifier(episode_id)}.jsonl"
        if path.is_symlink():
            raise ValueError("event file must not be a symlink")
        return path

    def _read_locked(self, episode_id: str) -> list[tuple[dict[str, Any], int]]:
        path = self._path(episode_id)
        if not path.exists():
            return []
        raw = path.read_bytes()
        lines = raw.splitlines(keepends=True)
        records: list[tuple[dict[str, Any], int]] = []
        event_ids: set[str] = set()
        offset = 0
        previous_checksum = ""
        for index, line in enumerate(lines):
            if not line.endswith(b"\n"):
                if index != len(lines) - 1:
                    raise EventCorruptionError("unterminated interior event")
                self._quarantine_tail(path, raw[offset:], offset)
                break
            try:
                event = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise EventCorruptionError(
                    f"invalid complete JSON event at offset {offset}"
                ) from error
            if not isinstance(event, dict):
                raise EventCorruptionError("event must be an object")
            if (
                type(event.get("schema_version")) is not int
                or event["schema_version"] != 1
                or event.get("episode_id") != episode_id
                or type(event.get("sequence")) is not int
                or event["sequence"] != index
                or event.get("previous_checksum") != previous_checksum
                or not isinstance(event.get("kind"), str)
                or not event["kind"]
                or type(event.get("timestamp")) not in (int, float)
                or not math.isfinite(event["timestamp"])
            ):
                raise EventCorruptionError("invalid event envelope, sequence or checksum chain")
            try:
                validate_identifier(event.get("event_id"))
                expected = hashlib.sha256(
                    canonical_json(
                        {key: value for key, value in event.items() if key != "checksum"}
                    )
                ).hexdigest()
            except (TypeError, ValueError) as error:
                raise EventCorruptionError("invalid event values") from error
            if event.get("checksum") != expected or event["event_id"] in event_ids:
                raise EventCorruptionError("event checksum mismatch or duplicate event ID")
            event_ids.add(event["event_id"])
            previous_checksum = expected
            records.append((event, offset))
            offset += len(line)
        return records

    @staticmethod
    def _quarantine_tail(path: Path, tail: bytes, offset: int) -> None:
        quarantine = path.with_name(f"{path.name}.torn-{uuid.uuid4().hex}")
        fd = os.open(quarantine, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(tail)
            stream.flush()
            os.fsync(stream.fileno())
        with path.open("r+b") as stream:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(path.parent)
