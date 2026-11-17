"""Durable request claims shared by CLI and the loopback web application."""

import base64
import hashlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

from copatch_rl.app.demo import build_demo
from copatch_rl.app.identity import validate_run_id
from copatch_rl.contracts import RunConfig, TaskSpec
from copatch_rl.harness.checkpoints import CheckpointStore
from copatch_rl.harness.events import EventStore, storage_lock
from copatch_rl.harness.state_db import StateDB, canonical_json, validate_identifier
from copatch_rl.harness.workflow import EpisodePaused, EpisodeRunner, Runtime

RunFactory = Callable[[str, dict[str, Any]], tuple[Runtime, TaskSpec, RunConfig]]


class RunService:
    def __init__(
        self,
        artifacts: Path,
        *,
        factory: RunFactory | None = None,
        descriptor: dict[str, Any] | None = None,
    ) -> None:
        self.artifacts = Path(artifacts)
        self.db = StateDB(self.artifacts / "app.sqlite3")
        self.requests = CheckpointStore(self.artifacts / "requests")
        self.descriptor = descriptor or {"source": "demo"}
        self.factory = factory or self._demo
        self._workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="copatch-run")
        self._capacity = BoundedSemaphore(16)

    def _demo(self, run_id: str, request: dict[str, Any]) -> tuple[Runtime, TaskSpec, RunConfig]:
        return build_demo(self.artifacts, run_id, request["path"], request["workflow"])

    def submit(
        self, request_id: str, request: dict[str, Any], *, background: bool = True
    ) -> dict[str, Any]:
        validate_run_id(request_id)
        normalized = self._validate_request(request)
        fingerprint = hashlib.sha256(
            canonical_json({"descriptor": self.descriptor, "request": normalized})
        ).hexdigest()
        if not self.db.claim_run(request_id, fingerprint):
            return self.db.get_run(request_id)
        try:
            self.requests.save(request_id, {"descriptor": self.descriptor, "request": normalized})
            if not self._capacity.acquire(blocking=False):
                self.db.fail_run(request_id, "QUEUE_CAPACITY")
            elif background:
                try:
                    self._workers.submit(self._execute, request_id, normalized)
                except RuntimeError:
                    self._capacity.release()
                    raise
            else:
                self._execute(request_id, normalized)
        except (OSError, ValueError, RuntimeError):
            self.db.fail_run(request_id, "REQUEST_START_FAILED")
            raise
        return self.db.get_run(request_id)

    def _validate_request(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict) or set(request) - {
            "path",
            "workflow",
            "pause_after_steps",
        }:
            raise ValueError("invalid request fields")
        if self.descriptor["source"] == "demo":
            path, workflow = request.get("path", "direct"), request.get("workflow", "dynamic")
            if path not in {"direct", "repair"} or workflow not in {"dynamic", "fixed", "single"}:
                raise ValueError("invalid demonstration selection")
            normalized = {"path": path, "workflow": workflow}
        else:
            if "path" in request or "workflow" in request:
                raise ValueError("registered task uses its host configuration")
            normalized = {}
        pause = request.get("pause_after_steps")
        if pause is not None:
            if type(pause) is not int or pause < 1:
                raise ValueError("pause boundary must be a positive step")
            normalized["pause_after_steps"] = pause
        return normalized

    def _execute(self, request_id: str, request: dict[str, Any]) -> None:
        try:
            # A CLI resume must wait until this worker commits its final/pause boundary.
            with storage_lock(self.artifacts / f".resume-{request_id}.lock"):
                self._execute_locked(request_id, request)
        finally:
            self._capacity.release()

    def _execute_locked(self, request_id: str, request: dict[str, Any]) -> None:
        try:
            runtime, task, config = self.factory(request_id, request)
            if runtime.artifacts.resolve() != self.artifacts.resolve():
                raise ValueError("factory artifacts must match the service store")
            record = EpisodeRunner(runtime).run_episode(
                task,
                config,
                episode_id=request_id,
                pause_after_steps=request.get("pause_after_steps"),
            )
            self.db.finish_run(request_id, record.model_dump(mode="json"))
        except EpisodePaused:
            self.db.finish_run(request_id, {"episode_id": request_id, "paused": True})
        except Exception as error:
            # Messages from providers may contain credentials; only a class label is persisted.
            self.db.fail_run(request_id, type(error).__name__)

    def inspect(self, run_id: str) -> dict[str, Any]:
        validate_identifier(run_id)
        request = self.db.get_run(run_id)
        events = EventStore(self.artifacts).read(run_id)
        checkpoint_path = self.artifacts / "checkpoints" / f"{run_id}.json"
        state = (
            CheckpointStore(self.artifacts / "checkpoints").load(run_id)
            if checkpoint_path.exists()
            else None
        )
        if request is None and not events and state is None:
            raise KeyError(run_id)
        result = {"request": request, "events": events, "record": None, "checkpoint_sources": {}}
        if state:
            result["record"] = state.get("record")
            for name, content in state.get("backend", {}).get("files", {}).items():
                result["checkpoint_sources"][name] = base64.b64decode(
                    content, validate=True
                ).decode("utf-8", errors="replace")
        return result

    def close(self) -> None:
        self._workers.shutdown(wait=True)
