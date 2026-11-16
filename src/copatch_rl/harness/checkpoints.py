"""Atomic host-only runtime checkpoints; these are not model/optimizer checkpoints."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from copatch_rl.harness.events import storage_lock
from copatch_rl.harness.state_db import (
    canonical_json,
    private_directory,
    sync_directory,
    validate_identifier,
)


class CheckpointStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        private_directory(self.root)
        self.lock_path = self.root / ".checkpoints.lock"

    def save(self, episode_id: str, state: dict[str, Any]) -> str:
        validate_identifier(episode_id)
        if not isinstance(state, dict):
            raise TypeError("checkpoint state must be a dictionary")
        payload = {"schema_version": 1, "episode_id": episode_id, "state": state}
        checksum = hashlib.sha256(canonical_json(payload)).hexdigest()
        encoded = canonical_json({**payload, "checksum": checksum}) + b"\n"
        with storage_lock(self.lock_path):
            destination = self._path(episode_id)
            fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=self.root)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, destination)
                sync_directory(self.root)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return checksum

    def load(self, episode_id: str) -> dict[str, Any]:
        validate_identifier(episode_id)
        with storage_lock(self.lock_path):
            try:
                payload = json.loads(self._path(episode_id).read_bytes())
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("checkpoint is not valid JSON") from error
            if (
                not isinstance(payload, dict)
                or set(payload) != {"schema_version", "episode_id", "state", "checksum"}
                or type(payload["schema_version"]) is not int
                or payload["schema_version"] != 1
                or payload["episode_id"] != episode_id
                or not isinstance(payload["state"], dict)
            ):
                raise ValueError("checkpoint schema or identity mismatch")
            expected = hashlib.sha256(
                canonical_json({key: value for key, value in payload.items() if key != "checksum"})
            ).hexdigest()
            if payload["checksum"] != expected:
                raise ValueError("checkpoint checksum mismatch")
            return payload["state"]

    def _path(self, episode_id: str) -> Path:
        path = self.root / f"{episode_id}.json"
        if path.is_symlink():
            raise ValueError("checkpoint must not be a symlink")
        return path
