"""Resumable evaluation batches over frozen conditions.

One row per attempt is appended to a JSONL journal; a resumed run skips
attempt keys that already exist, so a crash never double-counts a task.
Infrastructure failures are recorded as-is and retried only under an
explicit policy, never rewritten into a model failure.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from copatch_rl.contracts import ErrorCode
from copatch_rl.evaluation.conditions import Condition, TaskEntry
from copatch_rl.evaluation.metrics import GRADER_STATUSES, NOT_SUBMITTED, STATUSES, TaskRecord

INFRA_ERROR = "INFRA_ERROR"
_HOST_FAILURES = {
    ErrorCode.INFRA_ERROR,
    ErrorCode.API_RATE_LIMIT,
    ErrorCode.MODEL_ERROR,
    ErrorCode.TOOL_ERROR,
}

Key = tuple[str, str, str, int, int]


@contextmanager
def evaluation_lock(path: Path):
    """Nonblocking, crash-released OS lock for an evaluation run or journal."""
    if path.is_symlink():
        raise ValueError("evaluation lock cannot be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("evaluation writer already active") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("evaluation writer already active") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass(frozen=True)
class Attempt:
    run_id: str
    condition: str
    task_id: str
    seed: int
    attempt: int

    @property
    def key(self) -> Key:
        return (self.run_id, self.condition, self.task_id, self.seed, self.attempt)


@dataclass(frozen=True)
class Outcome:
    """What the injected harness reports after one episode."""

    submitted_snapshot_id: str | None
    initial_hash: str
    terminated_by: str
    cost: float | None
    real: bool
    episode_id: str | None = None
    initial_pass: bool | None = None
    public_pass: bool | None = None
    telemetry: dict[str, object] | None = None

    def ungraded_status(self) -> str | None:
        """Return the terminal status for an unsubmitted episode."""
        if self.terminated_by in (ErrorCode.SUBMITTED, "submit"):
            if not isinstance(self.submitted_snapshot_id, str) or not self.submitted_snapshot_id:
                raise ValueError("submitted outcome requires a snapshot ID")
            return None
        if self.submitted_snapshot_id is not None:
            raise ValueError("unsubmitted outcome cannot contain a submitted snapshot")
        reason = ErrorCode(self.terminated_by)
        if reason in _HOST_FAILURES:
            return INFRA_ERROR
        if reason in (ErrorCode.TIMEOUT, ErrorCode.INVALID_CODE):
            return reason.value
        return NOT_SUBMITTED


@dataclass(frozen=True)
class Row:
    attempt: Attempt
    submitted_snapshot_id: str | None
    initial_hash: str
    terminated_by: str
    status: str
    cost: float | None
    real: bool
    episode_id: str | None = None
    initial_pass: bool | None = None
    public_pass: bool | None = None
    telemetry: dict[str, object] | None = None

    @property
    def key(self) -> Key:
        return self.attempt.key

    def task_record(
        self,
        family: str,
        *,
        initial_pass: bool | None = None,
        public_pass: bool | None = None,
    ) -> TaskRecord:
        """Project a journaled attempt into the report's task/seed schema."""
        return TaskRecord(
            task_id=self.attempt.task_id,
            family=family,
            seed=self.attempt.seed,
            status=self.status,
            initial_pass=self.initial_pass if initial_pass is None else initial_pass,
            final_pass=None if self.status == INFRA_ERROR else self.status == "SUCCESS",
            cost=self.cost,
            public_pass=self.public_pass if public_pass is None else public_pass,
            terminated_by=self.terminated_by,
            episode_id=self.episode_id,
            telemetry=self.telemetry,
        )

    def dump(self) -> str:
        return json.dumps(
            {
                "run_id": self.attempt.run_id,
                "condition": self.attempt.condition,
                "task_id": self.attempt.task_id,
                "seed": self.attempt.seed,
                "attempt": self.attempt.attempt,
                "submitted_snapshot_id": self.submitted_snapshot_id,
                "initial_hash": self.initial_hash,
                "terminated_by": self.terminated_by,
                "status": self.status,
                "cost": self.cost,
                "real": self.real,
                "initial_pass": self.initial_pass,
                "public_pass": self.public_pass,
                "telemetry": self.telemetry,
                **({"episode_id": self.episode_id} if self.episode_id is not None else {}),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )


def _cost(value: int | float | None) -> float | None:
    if value is not None and (
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
    ):
        raise ValueError("cost must be a finite nonnegative amount or null")
    return None if value is None else float(value)


def _parse(line: str) -> Row:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("journal row must be an object")
    attempt = Attempt(
        run_id=str(data["run_id"]),
        condition=str(data["condition"]),
        task_id=str(data["task_id"]),
        seed=int(data["seed"]),
        attempt=int(data["attempt"]),
    )
    if data["status"] not in STATUSES:
        raise ValueError("unknown journal status")
    if type(data["real"]) is not bool or any(
        data.get(name) is not None and type(data[name]) is not bool
        for name in ("initial_pass", "public_pass")
    ):
        raise ValueError("invalid provenance or measured pass flag")
    snapshot_id = data["submitted_snapshot_id"]
    if snapshot_id is not None and (not isinstance(snapshot_id, str) or not snapshot_id):
        raise ValueError("invalid submitted snapshot ID")
    cost = data["cost"]
    if isinstance(cost, str):
        cost = float(cost)
    return Row(
        attempt=attempt,
        submitted_snapshot_id=snapshot_id,
        initial_hash=str(data["initial_hash"]),
        terminated_by=str(data["terminated_by"]),
        status=str(data["status"]),
        cost=_cost(cost),
        real=bool(data["real"]),
        episode_id=data.get("episode_id"),
        initial_pass=data.get("initial_pass"),
        public_pass=data.get("public_pass"),
        telemetry=data.get("telemetry"),
    )


class Journal:
    """Append-only attempt log. Only a truncated final line may be ignored."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._rows: list[Row] = []
        self._by_key: dict[Key, Row] = {}
        self._valid_bytes = 0
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        self._rows = []
        self._by_key = {}
        self._valid_bytes = 0
        lines = self.path.read_bytes().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                row = _parse(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeError) as exc:
                if index == len(lines) - 1 and not line.endswith(b"\n"):
                    return  # interrupted append; the tail is not a record
                raise ValueError("corrupt journal line") from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError("corrupt journal record") from exc
            if row.key in self._by_key:
                raise ValueError("duplicate attempt in journal")
            self._rows.append(row)
            self._by_key[row.key] = row
            self._valid_bytes += len(line)

    def rows(self) -> list[Row]:
        return list(self._rows)

    def get(self, key: Key) -> Row | None:
        return self._by_key.get(key)

    def append(self, row: Row) -> None:
        with evaluation_lock(self.path.with_name(self.path.name + ".lock")):
            if self.path.exists():
                self._load()
            self._append_locked(row)

    def _append_locked(self, row: Row) -> None:
        if row.key in self._by_key:
            raise ValueError("attempt already recorded")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            with self.path.open("r+b") as handle:
                handle.truncate(self._valid_bytes)
                if self._valid_bytes:
                    handle.seek(self._valid_bytes - 1)
                    if handle.read(1) != b"\n":
                        handle.seek(0, 2)
                        handle.write(b"\n")
                        self._valid_bytes += 1
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(row.dump() + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._valid_bytes = self.path.stat().st_size
        self._rows.append(row)
        self._by_key[row.key] = row


@dataclass(frozen=True)
class Report:
    rows: tuple[Row, ...]
    totals: dict[str, int]
    infra_error: int
    mock_rows: int
    cost: float | None
    total_attempts: int = 0

    @property
    def unknown_cost_rows(self) -> int:
        return sum(row.cost is None for row in self.rows)

    @property
    def attempts(self) -> int:
        return len(self.rows)


class Runner:
    """Drive one frozen condition; every attempt is journaled before returning."""

    def __init__(
        self,
        *,
        harness: Callable[[Condition, TaskEntry, int], Outcome],
        grader: Callable[[str, str], str],
        journal: Journal,
        max_attempts: int = 1,
        retry_on: Iterable[str] = (INFRA_ERROR,),
        attempt_harness: Callable[[Condition, TaskEntry, int, Attempt], Outcome] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._harness = harness
        self._grader = grader
        self._journal = journal
        self._max_attempts = max_attempts
        self._retry_on = frozenset(retry_on)
        self._attempt_harness = attempt_harness

    def _run_once(
        self, condition: Condition, task: TaskEntry, seed: int, number: int, run_id: str
    ) -> Row:
        attempt = Attempt(run_id, condition.group, task.task_id, seed, number)
        outcome = (
            self._harness(condition, task, seed)
            if self._attempt_harness is None
            else self._attempt_harness(condition, task, seed, attempt)
        )
        if not isinstance(outcome, Outcome):
            raise TypeError("harness must return an Outcome")
        if outcome.initial_hash != task.snapshot_hash or type(outcome.real) is not bool:
            raise ValueError(
                "harness outcome does not match the frozen task or provenance contract"
            )
        if any(
            value is not None and type(value) is not bool
            for value in (outcome.initial_pass, outcome.public_pass)
        ):
            raise ValueError("measured pass flags must be boolean or null")
        cost = _cost(outcome.cost)
        status = outcome.ungraded_status()
        if outcome.submitted_snapshot_id is not None:
            status = self._grader(outcome.submitted_snapshot_id, task.task_id)
            if status not in GRADER_STATUSES:
                raise ValueError("unknown grader status: " + str(status))
        assert status is not None
        return Row(
            attempt=attempt,
            submitted_snapshot_id=outcome.submitted_snapshot_id,
            initial_hash=outcome.initial_hash,
            terminated_by=outcome.terminated_by,
            status=status,
            cost=cost,
            real=outcome.real,
            episode_id=outcome.episode_id,
            initial_pass=outcome.initial_pass,
            public_pass=outcome.public_pass,
            telemetry=outcome.telemetry,
        )

    def run(
        self,
        condition: Condition,
        run_id: str,
        *,
        tasks: Sequence[TaskEntry] | None = None,
    ) -> Report:
        chosen = tuple(condition.tasks) if tasks is None else tuple(tasks)
        if [(t.task_id, t.snapshot_hash) for t in chosen] != [
            (t.task_id, t.snapshot_hash) for t in condition.tasks
        ]:
            raise ValueError("task manifest does not match the frozen condition")

        for task in chosen:
            for seed in condition.seeds:
                for number in range(self._max_attempts):
                    key = (run_id, condition.group, task.task_id, seed, number)
                    row = self._journal.get(key)
                    if row is None:
                        row = self._run_once(condition, task, seed, number, run_id)
                        self._journal.append(row)
                    if row.status not in self._retry_on:
                        break
        return self.report(run_id, condition.group)

    def report(self, run_id: str, condition: str) -> Report:
        from copatch_rl.evaluation.reports import summarize_behavior

        latest: dict[tuple[str, int], Row] = {}
        costs: dict[tuple[str, int], list[float | None]] = {}
        attempts: dict[tuple[str, int], list[Row]] = {}
        for row in self._journal.rows():
            if row.attempt.run_id != run_id or row.attempt.condition != condition:
                continue
            pair = (row.attempt.task_id, row.attempt.seed)
            costs.setdefault(pair, []).append(row.cost)
            attempts.setdefault(pair, []).append(row)
            current = latest.get(pair)
            if current is None or row.attempt.attempt > current.attempt.attempt:
                latest[pair] = row
        rows = tuple(
            replace(
                row,
                cost=(round(sum(values), 6) if all(x is not None for x in values) else None),
                telemetry=(
                    summarize_behavior([item.task_record("") for item in attempts[pair]])
                    if any(item.telemetry is not None for item in attempts[pair])
                    else None
                ),
            )
            for pair, row in sorted(latest.items())
            for values in (costs[pair],)
        )
        totals = Counter(row.status for row in rows)
        known_costs = tuple(row.cost for row in rows if row.cost is not None)
        return Report(
            rows=rows,
            totals={status: totals.get(status, 0) for status in STATUSES},
            infra_error=totals.get(INFRA_ERROR, 0),
            mock_rows=sum(1 for row in rows if not row.real),
            cost=round(sum(known_costs), 6) if len(known_costs) == len(rows) else None,
            total_attempts=sum(len(values) for values in costs.values()),
        )
