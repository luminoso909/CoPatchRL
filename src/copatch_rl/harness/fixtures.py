"""Synthetic backend for deterministic demonstrations; never executes candidate code."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from copatch_rl.contracts import ErrorCode
from copatch_rl.harness.execution import (
    BackendError,
    PublicFeedback,
    checked_identifier,
    checked_paths,
    export_files,
    restore_files,
    source_hash,
)
from copatch_rl.harness.patches import PatchError, apply_unified_patch, validate_path


class FixtureBackend:
    synthetic = True

    def __init__(
        self,
        files: Mapping[str, str],
        *,
        workspace_id: str = "fixture-workspace",
        task_id: str = "fixture-task",
        suite_id: str = "public",
        allowed_files: Iterable[str] | None = None,
        public_results: Sequence[PublicFeedback | str | Mapping[str, Any]] = (),
    ) -> None:
        self.workspace_id = checked_identifier(workspace_id)
        self.task_id, self.suite_id = task_id, suite_id
        existing = checked_paths(files)
        self._writable = checked_paths(existing if allowed_files is None else allowed_files)
        self._readable = checked_paths(existing | self._writable)
        self._initial = {name: text.encode("utf-8") for name, text in files.items()}
        self._new_files = self._writable - self._initial.keys()
        self._files = dict(self._initial)
        self.initial_hash = source_hash(self._initial)
        self._submitted: str | None = None
        self._results = [
            asdict(result)
            if isinstance(result, PublicFeedback)
            else {"status": result}
            if isinstance(result, str)
            else dict(result)
            for result in public_results
        ]
        self._results_hash = hashlib.sha256(
            json.dumps(self._results, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        self._result_index = 0
        self.snapshots: dict[str, dict[str, bytes]] = {}

    @property
    def files(self) -> dict[str, str]:
        return {name: content.decode("utf-8") for name, content in self._files.items()}

    def code_hash(self) -> str:
        return source_hash(self._files)

    def _authorize(self, path: str, *, write: bool = False) -> None:
        try:
            validate_path(path)
        except PatchError as exc:
            raise BackendError(ErrorCode.PERMISSION_DENIED, "Path is not permitted") from exc
        if path not in (self._writable if write else self._readable):
            raise BackendError(ErrorCode.PERMISSION_DENIED, "Path is not permitted")
        if write and self._submitted is not None:
            raise BackendError(ErrorCode.PERMISSION_DENIED, "Submitted workspace is frozen")

    def read_file(self, path: str) -> str:
        self._authorize(path)
        try:
            return self._files[path].decode("utf-8")
        except KeyError as exc:
            if path in self._new_files:
                return ""
            raise BackendError(ErrorCode.TOOL_ERROR, "Original file is missing") from exc
        except UnicodeError as exc:
            raise BackendError(ErrorCode.TOOL_ERROR, "File is unavailable as UTF-8 text") from exc

    def apply_patch(self, path: str, patch: str, base_hash: str) -> str:
        self._authorize(path, write=True)
        try:
            if base_hash != self.code_hash():
                raise PatchError("Patch base hash does not match")
            after = apply_unified_patch(path, self._files.get(path), patch)
            proposed = dict(self._files)
            if after is None:
                del proposed[path]
            else:
                proposed[path] = after
            names = set(proposed)
            if any(
                "/".join(name.split("/")[:i]) in names
                for name in names
                for i in range(1, len(name.split("/")))
            ):
                raise PatchError("File directory collision")
        except (PatchError, KeyError, TypeError) as exc:
            raise BackendError(ErrorCode.INVALID_ACTION, "Patch does not match its target") from exc
        self._files = proposed
        return self.code_hash()

    def run_public_tests(self, suite_id: str) -> PublicFeedback:
        if suite_id != self.suite_id:
            return PublicFeedback("PERMISSION_DENIED", self.code_hash(), "Suite association denied")
        if self._result_index >= len(self._results):
            return PublicFeedback(
                "INFRA_ERROR",
                self.code_hash(),
                "No synthetic test result configured",
                {"synthetic": True},
            )
        result = self._results[self._result_index]
        self._result_index += 1
        return PublicFeedback(
            result["status"],
            result.get("code_hash", self.code_hash()),
            result.get("summary", "Synthetic fixture: " + result["status"]),
            {**result.get("data", {}), "synthetic": True},
        )

    def run_public_tests_limited(self, suite_id: str, timeout: float) -> PublicFeedback:
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Public-test timeout must be finite and nonnegative")
        if timeout == 0:
            return PublicFeedback(
                "TIMEOUT",
                self.code_hash(),
                "Public-test wall-clock deadline exhausted",
                {"synthetic": True, "deadline_exceeded": True},
            )
        return self.run_public_tests(suite_id)

    def submit(self, snapshot_id: str) -> str:
        checked_identifier(snapshot_id)
        if self._submitted is not None:
            raise BackendError(ErrorCode.PERMISSION_DENIED, "Workspace is already submitted")
        if snapshot_id in self.snapshots:
            raise BackendError(
                ErrorCode.INVALID_ACTION, "Snapshot identifier is already registered"
            )
        self.snapshots[snapshot_id] = dict(self._files)
        self._submitted = snapshot_id
        return snapshot_id

    def export_state(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "workspace_id": self.workspace_id,
            "initial_hash": self.initial_hash,
            "synthetic": True,
            "readable_files": sorted(self._readable),
            "allowed_files": sorted(self._writable),
            "files": export_files(self._files),
            "code_hash": self.code_hash(),
            "submitted_snapshot_id": self._submitted,
            "fixture_result_index": self._result_index,
            "fixture_results_hash": self._results_hash,
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        files, submitted = restore_files(
            state,
            task_id=self.task_id,
            workspace_id=self.workspace_id,
            initial=self._initial,
            readable=self._readable,
            writable=self._writable,
            synthetic=True,
        )
        index = state.get("fixture_result_index")
        if (
            type(index) is not int
            or not 0 <= index <= len(self._results)
            or state.get("fixture_results_hash") != self._results_hash
        ):
            raise BackendError(ErrorCode.INFRA_ERROR, "Invalid synthetic test checkpoint")
        if submitted in self.snapshots and self.snapshots[submitted] != files:
            raise BackendError(ErrorCode.INFRA_ERROR, "Snapshot identifier is already registered")
        if submitted is not None:
            self.snapshots[submitted] = dict(files)
        self._files, self._submitted, self._result_index = files, submitted, index
