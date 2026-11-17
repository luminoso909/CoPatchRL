"""B-owned adaptation of C's workspaces and public executor.

C imports are lazy: an unmerged C implementation cannot silently become a fixture.
Checkpoint dictionaries contain host-only source bytes and must never enter prompts.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import inspect
import math
import re
import threading
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any, Protocol
from uuid import uuid4

from copatch_rl.contracts import ErrorCode
from copatch_rl.harness.patches import PatchError, apply_unified_patch, validate_path


class BackendError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PublicFeedback:
    status: str
    code_hash: str | None
    summary: str
    data: dict[str, Any] = field(default_factory=dict)


class ExecutionBackend(Protocol):
    workspace_id: str
    initial_hash: str
    synthetic: bool

    def code_hash(self) -> str: ...
    def read_file(self, path: str) -> str: ...
    def apply_patch(self, path: str, patch: str, base_hash: str) -> str: ...
    def run_public_tests(self, suite_id: str) -> PublicFeedback: ...
    def run_public_tests_limited(self, suite_id: str, timeout: float) -> PublicFeedback: ...
    def submit(self, snapshot_id: str) -> str: ...
    def export_state(self) -> dict[str, Any]: ...
    def restore_state(self, state: Mapping[str, Any]) -> None: ...


def source_hash(files: Mapping[str, bytes]) -> str:
    """C's source-v1 format, used by synthetic fixtures and checkpoint validation."""
    digest = hashlib.sha256(b"copatch-source-v1\0")
    for name, content in sorted(files.items()):
        for value in (name.encode("utf-8"), content):
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
    return "sha256:" + digest.hexdigest()


def checked_paths(paths: Iterable[str]) -> frozenset[str]:
    result = tuple(validate_path(path) for path in paths)
    if len({path.casefold() for path in result}) != len(result):
        raise PatchError("Duplicate or case-aliased paths")
    return frozenset(result)


def checked_identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise BackendError(ErrorCode.INVALID_ACTION, "Invalid snapshot or workspace identifier")
    return value


def export_files(files: Mapping[str, bytes]) -> dict[str, str]:
    return {
        name: base64.b64encode(content).decode("ascii") for name, content in sorted(files.items())
    }


def restore_files(
    state: Mapping[str, Any],
    *,
    task_id: str,
    workspace_id: str,
    initial: Mapping[str, bytes],
    readable: frozenset[str],
    writable: frozenset[str],
    synthetic: bool,
) -> tuple[dict[str, bytes], str | None]:
    """Validate all checkpoint content before changing a live workspace."""
    try:
        if (
            type(state["schema_version"]) is not int
            or state["schema_version"] != 1
            or state["task_id"] != task_id
            or state["workspace_id"] != workspace_id
            or state["initial_hash"] != source_hash(initial)
            or state["synthetic"] is not synthetic
            or state["readable_files"] != sorted(readable)
            or state["allowed_files"] != sorted(writable)
        ):
            raise ValueError("checkpoint identity mismatch")
        encoded = state["files"]
        if not isinstance(encoded, dict) or not all(isinstance(v, str) for v in encoded.values()):
            raise ValueError("invalid file records")
        names = checked_paths(encoded)
        if not names <= readable:
            raise ValueError("checkpoint path out of scope")
        files = {name: base64.b64decode(value, validate=True) for name, value in encoded.items()}
        if any(
            files.get(name) != content for name, content in initial.items() if name not in writable
        ):
            raise ValueError("readonly source changed")
        if any(name not in writable for name in files.keys() - initial.keys()):
            raise ValueError("new file not authorized")
        if source_hash(files) != state["code_hash"]:
            raise ValueError("checkpoint hash mismatch")
        if any(parent in names for name in names for parent in _parents(name)):
            raise ValueError("file directory collision")
        submitted = state["submitted_snapshot_id"]
        if submitted is not None:
            checked_identifier(submitted)
        return files, submitted
    except (KeyError, TypeError, ValueError, binascii.Error, BackendError) as exc:
        raise BackendError(ErrorCode.INFRA_ERROR, "Invalid workspace checkpoint") from exc


def _parents(name: str) -> list[str]:
    parts = name.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


class CExecutionBackend:
    """Wrap C objects; the optional factory builds a fresh trusted workspace on resume."""

    def __init__(
        self,
        workspace: Any,
        executor: Any,
        *,
        task_id: str,
        workspace_id: str,
        readable_files: Iterable[str],
        allowed_files: Iterable[str],
        snapshot_store: MutableMapping[str, Any] | None = None,
        restore_factory: Callable[[], tuple[Any, Any]] | None = None,
        synthetic: bool = False,
    ) -> None:
        self.workspace_id = checked_identifier(workspace_id)
        self.task_id = task_id
        self.synthetic = synthetic
        self._readable = checked_paths(readable_files)
        self._writable = checked_paths(allowed_files)
        if not self._writable <= self._readable:
            raise ValueError("Writable files must be readable")
        self._workspace, self._executor = workspace, executor
        self._snapshot_store = {} if snapshot_store is None else snapshot_store
        self._restore_factory = restore_factory
        self._initial = dict(workspace.snapshot("initial").files)
        self._new_files = self._writable - self._initial.keys()
        self.initial_hash = source_hash(self._initial)
        self._submitted: str | None = None
        self._first_revision: Any | None = None

    @property
    def first_revision_snapshot_id(self) -> str | None:
        return None if self._first_revision is None else self._first_revision.snapshot_id

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        workspace_id: str,
        root: Path,
        initial_root: Path,
        readable_files: Iterable[str],
        allowed_files: Iterable[str],
        suite_id: str,
        suites: Mapping[str, Any],
        image: str,
        snapshot_store: MutableMapping[str, Any] | None = None,
        limits: Any = None,
        runner: Callable[..., Any] | None = None,
        new_files: Iterable[str] = (),
        synthetic: bool = False,
        resume: bool = False,
    ) -> CExecutionBackend:
        from copatch_rl.execution.public_tests import Binding, Executor
        from copatch_rl.execution.sandbox import Limits
        from copatch_rl.execution.workspace import RecoveryRecord, Workspace

        checked_identifier(workspace_id)
        readable, writable, additions = (
            checked_paths(readable_files),
            checked_paths(allowed_files),
            checked_paths(new_files),
        )
        if additions & readable:
            raise ValueError("New files must not duplicate initial paths")
        options = {"limits": limits if limits is not None else Limits()}
        if runner is not None:
            options["runner"] = runner

        def executor_for(workspace: Any) -> Any:
            return Executor(
                {workspace_id: Binding(task_id, suite_id, workspace)}, suites, image, **options
            )

        physical_id = "resume-" + uuid4().hex if resume else workspace_id
        workspace = Workspace(root, physical_id, initial_root, readable, writable)
        initial_hash = workspace.source_hash()
        workspace.allow_new_files(additions)

        def restore_factory() -> tuple[Any, Any]:
            # Physical directory changes; public workspace identity remains stable.
            restored = Workspace.restore(
                root,
                "resume-" + uuid4().hex,
                initial_root,
                readable,
                writable,
                RecoveryRecord("registered-initial", "defective", initial_hash),
            )
            restored.allow_new_files(additions)
            return restored, executor_for(restored)

        return cls(
            workspace,
            executor_for(workspace),
            task_id=task_id,
            workspace_id=workspace_id,
            readable_files=readable | additions,
            allowed_files=writable | additions,
            snapshot_store=snapshot_store,
            restore_factory=restore_factory,
            synthetic=synthetic,
        )

    def code_hash(self) -> str:
        try:
            return self._workspace.source_hash()
        except (OSError, ValueError, PermissionError) as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Workspace hash is unavailable") from exc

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
            return self._workspace.read_file(path)
        except FileNotFoundError as exc:
            if path in self._new_files:
                # An explicitly preauthorized creation target has no preimage yet.
                # Only a genuine missing-file error is empty; permission failures,
                # unknown paths, and missing original files still fail explicitly.
                return ""
            raise BackendError(ErrorCode.TOOL_ERROR, "Original file is missing") from exc
        except PermissionError as exc:
            raise BackendError(ErrorCode.PERMISSION_DENIED, "File access denied") from exc
        except (OSError, ValueError, UnicodeError) as exc:
            raise BackendError(ErrorCode.TOOL_ERROR, "File is unavailable as UTF-8 text") from exc

    def apply_patch(self, path: str, patch: str, base_hash: str) -> str:
        from copatch_rl.execution.workspace import FileChange

        self._authorize(path, write=True)
        try:
            snapshot = self._workspace.snapshot("patch-base")
            if snapshot.code_hash != base_hash:
                raise PatchError("Patch base hash does not match")
            before = dict(snapshot.files).get(path)
            after = apply_unified_patch(path, before, patch)
            new_hash = self._workspace.apply_changes((FileChange(path, before, after),), base_hash)
            if self._first_revision is None and new_hash != base_hash:
                self._first_revision = self._workspace.snapshot(f"{self.workspace_id}-first")
                self._register(self._first_revision, purpose="first_revision")
            return new_hash
        except PermissionError as exc:
            raise BackendError(ErrorCode.PERMISSION_DENIED, "Patch access denied") from exc
        except (PatchError, ValueError, TypeError) as exc:
            raise BackendError(ErrorCode.INVALID_ACTION, "Patch does not match its target") from exc
        except OSError as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Workspace update failed") from exc

    def run_public_tests(self, suite_id: str) -> PublicFeedback:
        return self._public_feedback(self._executor, suite_id)

    def run_public_tests_limited(self, suite_id: str, timeout: float) -> PublicFeedback:
        """One wall-clock deadline across all cases, without mutating C's shared executor.

        C shares cancellation/deadlines across Docker setup and candidate execution.
        Mandatory container cleanup has a separate bounded safety grace; an expired
        evaluation never becomes a successful public test.
        """
        from copatch_rl.execution.public_tests import Executor
        from copatch_rl.execution.sandbox import ExecutionResult

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Public-test timeout must be finite and nonnegative")
        deadline = monotonic() + timeout
        original = self._executor
        if not isinstance(original, Executor):
            raise BackendError(ErrorCode.INFRA_ERROR, "Unsupported bounded public executor")
        original_runner = original._runner
        parameters = inspect.signature(original_runner).parameters.values()
        accepts_cancel = any(
            parameter.name == "cancel" or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

        accepts_deadline = any(
            parameter.name == "deadline" or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

        def limited_runner(snapshot: Any, entrypoint: str, image: str, limits: Any) -> Any:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return ExecutionResult(
                    "TIMEOUT", None, b"", False, snapshot.code_hash, image, "unavailable"
                )
            bounded = replace(limits, seconds=min(limits.seconds, remaining))
            cancel = threading.Event()
            timer = threading.Timer(remaining, cancel.set)
            timer.daemon = True
            timer.start()
            try:
                kwargs = {"cancel": cancel} if accepts_cancel else {}
                if accepts_deadline:
                    kwargs["deadline"] = deadline
                result = original_runner(snapshot, entrypoint, image, bounded, **kwargs)
            finally:
                timer.cancel()
            if monotonic() >= deadline:
                return replace(result, status="TIMEOUT")
            return result

        # C exposes these constructor inputs internally. Keep this dependency
        # here until A approves a public executor factory; never change its fields.
        bounded_executor = Executor(
            original._bindings,
            original._suites,
            original._image,
            original._limits,
            runner=limited_runner,
        )
        feedback = self._public_feedback(bounded_executor, suite_id)
        if monotonic() >= deadline and feedback.status not in {"PERMISSION_DENIED", "INFRA_ERROR"}:
            return PublicFeedback(
                "TIMEOUT",
                feedback.code_hash,
                "Public-test wall-clock deadline exhausted",
                {**feedback.data, "deadline_exceeded": True},
            )
        return feedback

    def _public_feedback(self, executor: Any, suite_id: str) -> PublicFeedback:
        try:
            result = executor.run_public_tests(self.workspace_id, suite_id)
        except (OSError, ValueError, RuntimeError) as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Public executor is unavailable") from exc
        return PublicFeedback(
            result.status,
            result.code_hash,
            result.summary,
            {
                "total": result.total,
                "passed": result.passed,
                "failed": result.failed,
                "not_run": result.not_run,
                "exit_codes": list(result.exit_codes),
                "diagnostic_only": result.diagnostic_only,
            },
        )

    def _register(self, snapshot: Any, *, purpose: str = "submission") -> None:
        from copatch_rl.execution.grader import Frozen

        old = self._snapshot_store.get(snapshot.snapshot_id)
        if old is not None and (
            old.task_id != self.task_id or old.snapshot != snapshot or old.purpose != purpose
        ):
            raise BackendError(ErrorCode.INFRA_ERROR, "Snapshot identifier is already registered")
        self._snapshot_store[snapshot.snapshot_id] = Frozen(
            self.task_id, snapshot, snapshot.code_hash, purpose=purpose
        )

    def submit(self, snapshot_id: str) -> str:
        checked_identifier(snapshot_id)
        if snapshot_id in self._snapshot_store:
            raise BackendError(
                ErrorCode.INVALID_ACTION, "Snapshot identifier is already registered"
            )
        try:
            snapshot = self._workspace.submit(snapshot_id)
        except PermissionError as exc:
            raise BackendError(
                ErrorCode.PERMISSION_DENIED, "Workspace is already submitted"
            ) from exc
        except (OSError, ValueError) as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Unable to freeze workspace") from exc
        self._register(snapshot)
        self._submitted = snapshot_id
        return snapshot_id

    def export_state(self) -> dict[str, Any]:
        try:
            snapshot = self._workspace.snapshot("checkpoint")
        except (OSError, ValueError) as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Unable to checkpoint workspace") from exc
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "workspace_id": self.workspace_id,
            "initial_hash": self.initial_hash,
            "synthetic": self.synthetic,
            "readable_files": sorted(self._readable),
            "allowed_files": sorted(self._writable),
            "files": export_files(dict(snapshot.files)),
            "code_hash": snapshot.code_hash,
            "submitted_snapshot_id": self._submitted,
            "first_revision": None
            if self._first_revision is None
            else {
                "snapshot_id": self._first_revision.snapshot_id,
                "code_hash": self._first_revision.code_hash,
                "files": export_files(dict(self._first_revision.files)),
            },
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        from copatch_rl.execution.workspace import FileChange, Snapshot

        files, submitted = restore_files(
            state,
            task_id=self.task_id,
            workspace_id=self.workspace_id,
            initial=self._initial,
            readable=self._readable,
            writable=self._writable,
            synthetic=self.synthetic,
        )
        if self._restore_factory is None:
            raise BackendError(ErrorCode.INFRA_ERROR, "A trusted restore factory is required")
        try:
            first_revision = None
            first = state.get("first_revision")
            if first is not None:
                if not isinstance(first, dict) or set(first) != {
                    "snapshot_id",
                    "code_hash",
                    "files",
                }:
                    raise ValueError("invalid first revision checkpoint")
                if first["snapshot_id"] != f"{self.workspace_id}-first":
                    raise ValueError("first revision identity mismatch")
                first_files, _ = restore_files(
                    {
                        **state,
                        "files": first["files"],
                        "code_hash": first["code_hash"],
                        "submitted_snapshot_id": first["snapshot_id"],
                    },
                    task_id=self.task_id,
                    workspace_id=self.workspace_id,
                    initial=self._initial,
                    readable=self._readable,
                    writable=self._writable,
                    synthetic=self.synthetic,
                )
                first_revision = Snapshot(
                    first["snapshot_id"], tuple(sorted(first_files.items())), first["code_hash"]
                )
            workspace, executor = self._restore_factory()
            initial = workspace.snapshot("restored-initial")
            if initial.code_hash != self.initial_hash or dict(initial.files) != self._initial:
                raise ValueError("restore factory changed initial source")
            changes = [
                FileChange(name, self._initial.get(name), files.get(name))
                for name in sorted(self._initial.keys() | files.keys())
                if self._initial.get(name) != files.get(name)
            ]
            if changes:
                workspace.apply_changes(changes, self.initial_hash)
            if workspace.source_hash() != state["code_hash"]:
                raise ValueError("restored source hash mismatch")
            if first_revision is not None:
                self._register(first_revision, purpose="first_revision")
            if submitted is not None:
                snapshot = workspace.submit(submitted)
                self._register(snapshot)
        except BackendError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise BackendError(ErrorCode.INFRA_ERROR, "Workspace restoration failed") from exc
        self._workspace, self._executor = workspace, executor
        self._submitted = submitted
        self._first_revision = first_revision
