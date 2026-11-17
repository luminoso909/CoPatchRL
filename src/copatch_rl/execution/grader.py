"""Host-only grading of registered frozen snapshots; never model observations."""

import ast
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from copatch_rl.contracts import GraderResult
from copatch_rl.execution.sandbox import ExecutionResult, Limits, run_python
from copatch_rl.execution.workspace import Snapshot, _hash, _manifest, _relative


@dataclass(frozen=True)
class Frozen:
    task_id: str
    snapshot: Snapshot
    registered_hash: str
    submitted: bool = True
    purpose: str = "submission"


@dataclass(frozen=True)
class Case:
    args_json: str
    expected_json: str


@dataclass(frozen=True)
class RepositoryCase:
    """Host oracle mapped to one audited upstream F2P/P2P identifier.

    The sandbox sees one call's inputs; expected values and the case inventory
    stay in the host. Arbitrary in-process pytest reports remain diagnostic.
    """

    case_id: str
    source_path: str
    function: str
    args_json: str
    expected_json: str


@dataclass(frozen=True)
class Task:
    source_path: str
    function: str
    cases: tuple[Case, ...]
    f2p: tuple[str, ...] = ()
    p2p: tuple[str, ...] = ()
    repository_cases: tuple[RepositoryCase, ...] = ()
    task_id: str | None = None


class _TaskFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, ge=1, le=1)
    task_id: str = Field(min_length=1)
    source_path: str = ""
    function: str = ""
    cases: tuple[Case, ...] = ()
    f2p: tuple[str, ...] = ()
    p2p: tuple[str, ...] = ()
    repository_cases: tuple[RepositoryCase, ...] = ()


def load_task(path: Path) -> Task:
    """Load host-only grader registration; never include it in model context."""
    record = _TaskFile.model_validate_json(Path(path).read_bytes())
    if record.f2p or record.p2p:
        _check_repository_cases(record.f2p, record.p2p, record.repository_cases)
    elif not record.cases or record.repository_cases:
        raise ValueError("function registration requires nonempty cases")
    for case in (*record.cases, *record.repository_cases):
        if not isinstance(_json(case.args_json), list):
            raise ValueError("case arguments must be a JSON array")
        _json(case.expected_json)
    return Task(
        record.source_path,
        record.function,
        record.cases,
        record.f2p,
        record.p2p,
        record.repository_cases,
        record.task_id,
    )


def _check_repository_cases(
    f2p: tuple[str, ...], p2p: tuple[str, ...], cases: tuple[RepositoryCase, ...]
) -> None:
    nodes = f2p + p2p
    identifiers = tuple(case.case_id for case in cases)
    if (
        not f2p
        or any(not name for name in nodes)
        or len(set(nodes)) != len(nodes)
        or len(set(identifiers)) != len(identifiers)
        or set(identifiers) != set(nodes)
    ):
        raise ValueError("host oracle must exactly cover unique F2P/P2P IDs")


@dataclass(frozen=True)
class RepositoryDiagnostic:
    collected: tuple[str, ...]
    outcomes: tuple[tuple[str, str], ...]
    diagnostic_only: bool = True
    collection_failed: bool = False


@dataclass(frozen=True)
class Detail:
    passed: int = 0
    failed: int = 0
    diagnostic_only: bool = False
    reason: str = ""


def _json(text: str) -> object:
    value = json.loads(text)
    json.dumps(value, allow_nan=False)
    return value


def _driver(task: Task, case: Case) -> bytes:
    # Only this input, never expected values, case lists, or private test scripts.
    worker = (
        "import os,sys,json,importlib.util\n"
        "write=os.write; dump=json.dumps; fd=int(sys.argv[1])\n"
        'sys.path.insert(0,"/source")\n'
        's=importlib.util.spec_from_file_location("candidate",'
        + repr("/source/" + task.source_path)
        + ")\n"
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
        "v=getattr(m," + repr(task.function) + ")(*json.loads(" + repr(case.args_json) + "))\n"
        "b=dump(v,allow_nan=False).encode()\n"
        "while b: b=b[write(fd,b):]\n"
    )
    return (
        "import os,sys,subprocess\nr,w=os.pipe()\n"
        'p=subprocess.Popen([sys.executable,"-I","-B","-c",' + repr(worker) + ",str(w)],"
        "pass_fds=(w,),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
        "os.close(w)\nwhile b:=os.read(r,4096):\n"
        " sys.stdout.buffer.write(b); sys.stdout.buffer.flush()\n"
        "os.close(r)\np.wait()\nsys.exit(0 if p.returncode==0 else 21)\n"
    ).encode()


class Grader:
    def __init__(
        self,
        snapshot_store: Mapping[str, Frozen],
        tasks: Mapping[str, Task],
        image: str,
        limits: Limits = Limits(),
        *,
        runner: Callable[..., ExecutionResult] = run_python,
        repository_runner: Callable[..., RepositoryDiagnostic] | None = None,
    ) -> None:
        self._store = snapshot_store
        self._tasks = dict(tasks)
        self._image = image
        self._limits = limits
        self._runner = runner
        self._repository_runner = repository_runner
        self.details: dict[tuple[str, str], Detail] = {}

    def score(self, submitted_snapshot_id: str, task_id: str) -> GraderResult:
        key = (submitted_snapshot_id, task_id)
        self.details[key] = Detail(reason="unavailable")
        status = "INFRA_ERROR"
        try:
            frozen = self._store[submitted_snapshot_id]
            snapshot = frozen.snapshot
            task = self._tasks[task_id]
            if task.task_id is not None and task.task_id != task_id:
                raise ValueError("grader registration belongs to a different task")
            if (
                not frozen.submitted
                or frozen.purpose not in {"submission", "first_revision"}
                or frozen.task_id != task_id
                or snapshot.snapshot_id != submitted_snapshot_id
                or _hash(snapshot.files) != snapshot.code_hash
                or snapshot.code_hash != frozen.registered_hash
            ):
                raise ValueError("snapshot registration mismatch")
            _manifest(name for name, _ in snapshot.files)
            if snapshot.files != tuple(sorted(snapshot.files)):
                raise ValueError("noncanonical snapshot")
            if task.f2p or task.p2p:
                status = self._repository(snapshot, task, key)
            else:
                status = self._function(snapshot, task, key)
        except (
            KeyError,
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            RecursionError,
            UnicodeError,
        ):
            status = "INFRA_ERROR"
        return GraderResult(
            task_id=task_id, submitted_snapshot_id=submitted_snapshot_id, status=status
        )

    def _repository(self, snapshot: Snapshot, task: Task, key: tuple[str, str]) -> str:
        nodes = task.f2p + task.p2p
        if task.repository_cases:
            _check_repository_cases(task.f2p, task.p2p, task.repository_cases)
            passed = failed = 0
            for case in task.repository_cases:
                call = Task(
                    case.source_path, case.function, (Case(case.args_json, case.expected_json),)
                )
                status = self._function(snapshot, call, key)
                if status not in {"SUCCESS", "TEST_FAILED"}:
                    return status
                passed += status == "SUCCESS"
                failed += status == "TEST_FAILED"
            self.details[key] = Detail(passed, failed, False, "Host oracle F2P/P2P")
            return "TEST_FAILED" if failed else "SUCCESS"
        self.details[key] = Detail(diagnostic_only=True, reason="Diagnostic unavailable")
        if not task.f2p or len(set(nodes)) != len(nodes) or self._repository_runner is None:
            return "INFRA_ERROR"
        # Adapter receives only predeclared upstream/public IDs, never private assets.
        report = self._repository_runner(snapshot, nodes)
        pairs = dict(report.outcomes)
        if (
            report.collection_failed
            or len(report.collected) != len(nodes)
            or set(report.collected) != set(nodes)
            or len(pairs) != len(report.outcomes)
            or set(pairs) != set(nodes)
        ):
            return "INFRA_ERROR"
        passed = sum(value == "passed" for value in pairs.values())
        self.details[key] = Detail(
            passed, len(nodes) - passed, True, "Diagnostic F2P/P2P; no trusted SUCCESS"
        )
        return "INFRA_ERROR"

    def _function(self, snapshot: Snapshot, task: Task, key: tuple[str, str]) -> str:
        if not task.cases or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", task.function):
            return "INFRA_ERROR"
        _relative(task.source_path)
        files = dict(snapshot.files)
        if "__copatch_grade__.py" in files:
            return "INFRA_ERROR"
        for case in task.cases:
            if not isinstance(_json(case.args_json), list):
                return "INFRA_ERROR"
            _json(case.expected_json)
        try:
            ast.parse(files[task.source_path])
        except SyntaxError:
            return "INVALID_CODE"
        passed = failed = 0
        for case in task.cases:
            entries = tuple(
                sorted((*snapshot.files, ("__copatch_grade__.py", _driver(task, case))))
            )
            execution = Snapshot("grade-input", entries, _hash(entries))
            result = self._runner(execution, "__copatch_grade__.py", self._image, self._limits)
            if result.code_hash != execution.code_hash:
                return "INFRA_ERROR"
            if result.status == "TIMEOUT":
                return "TIMEOUT"
            if result.status in {"RESOURCE_LIMIT", "OUTPUT_LIMIT"}:
                return "TEST_FAILED"
            if result.status != "EXITED" or result.truncated:
                return "INFRA_ERROR"
            if result.exit_code == 21:
                failed += 1
            elif result.exit_code == 0:
                try:
                    actual = _json(result.output.decode("utf-8"))
                except (ValueError, UnicodeError, RecursionError):
                    failed += 1
                    continue
                expected = _json(case.expected_json)
                if json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True):
                    passed += 1
                else:
                    failed += 1
            else:
                return "INFRA_ERROR"
        self.details[key] = Detail(passed, failed)
        return "TEST_FAILED" if failed else "SUCCESS"
