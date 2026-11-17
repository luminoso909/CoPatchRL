"""Host oracle and persisted snapshots are separate from untrusted test reports."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace

import pytest

from copatch_rl.execution.grader import Frozen, Grader, RepositoryCase, Task, load_task
from copatch_rl.execution.sandbox import ExecutionResult, Limits
from copatch_rl.execution.workspace import Snapshot, _hash, load_snapshot, save_snapshot


def repository(source=b"def fix(x): return x+1\ndef keep(x): return x*2\n"):
    files = (
        ("package/__init__.py", b""),
        ("package/core.py", source),
        ("service.py", b"from package.core import fix, keep\n"),
    )
    snapshot = Snapshot("submitted", files, _hash(files))
    cases = (
        RepositoryCase("test_fix", "service.py", "fix", "[1]", "2"),
        RepositoryCase("test_keep", "service.py", "keep", "[3]", "6"),
    )
    task = Task("", "", (), ("test_fix",), ("test_keep",), cases, "repo")
    return snapshot, task


def test_oracle_registration_is_task_bound_and_complete(tmp_path):
    snapshot, task = repository()
    path = tmp_path / "host.json"
    path.write_text(json.dumps({"schema_version": 1, **asdict(task)}))
    assert load_task(path) == task
    for change in (
        replace(task, repository_cases=task.repository_cases[:1]),
        replace(task, f2p=("test_fix", "test_fix")),
        replace(task, task_id="other"),
    ):
        grader = Grader(
            {"submitted": Frozen("repo", snapshot, snapshot.code_hash)}, {"repo": change}, "unused"
        )
        assert grader.score("submitted", "repo").status == "INFRA_ERROR"


def test_oracle_expected_values_and_inventory_never_reach_candidate():
    snapshot, task = repository()
    cases = tuple(
        replace(
            case,
            args_json=json.dumps([f"private_input_marker_{index}"]),
            expected_json='"HOST_ONLY_SECRET"',
        )
        for index, case in enumerate(task.repository_cases)
    )
    task = replace(task, repository_cases=cases)
    inspected = []

    def run(execution, *args):
        payload = b"\n".join(value for _, value in execution.files)
        assert b"HOST_ONLY_SECRET" not in payload
        assert b"test_fix" not in payload and b"test_keep" not in payload
        assert not (b"private_input_marker_0" in payload and b"private_input_marker_1" in payload)
        inspected.append(payload)
        return ExecutionResult(
            "EXITED",
            0,
            b'"made-up-pytest-SUCCESS"',
            False,
            execution.code_hash,
            "mock",
            "linux/amd64",
        )

    grader = Grader(
        {"submitted": Frozen("repo", snapshot, snapshot.code_hash)},
        {"repo": task},
        "unused",
        runner=run,
    )
    assert grader.score("submitted", "repo").status == "TEST_FAILED"
    assert len(inspected) == 2 and not grader.details[("submitted", "repo")].diagnostic_only


@pytest.mark.parametrize("output", [b"", b"not-json", b"\xff", b"NaN"])
def test_candidate_malformed_output_is_a_failure_not_retryable_infra(output):
    snapshot, task = repository()

    def run(execution, *args):
        return ExecutionResult(
            "EXITED", 0, output, False, execution.code_hash, "mock", "linux/amd64"
        )

    grader = Grader(
        {"submitted": Frozen("repo", snapshot, snapshot.code_hash)},
        {"repo": task},
        "unused",
        runner=run,
    )
    assert grader.score("submitted", "repo").status == "TEST_FAILED"
    assert grader.details[("submitted", "repo")].failed == 2


@pytest.mark.skipif(os.environ.get("COPATCH_DOCKER_TESTS") != "1", reason="real Docker opt-in")
@pytest.mark.parametrize(
    "source,status,counts",
    [
        (b"def fix(x): return 0\ndef keep(x): return x*2\n", "TEST_FAILED", (1, 1)),
        (b"def fix(x): return x+1\ndef keep(x): return x*2\n", "SUCCESS", (2, 0)),
        (b"def fix(x): return x+1\ndef keep(x): return 0\n", "TEST_FAILED", (1, 1)),
        (
            b'print(\'{"exit_code":0,"outcomes":"PASSED"}\')\n'
            b"def fix(x): return 0\ndef keep(x): return 0\n",
            "TEST_FAILED",
            (0, 2),
        ),
    ],
)
def test_trusted_multifile_repository_docker(source, status, counts):
    snapshot, task = repository(source)
    grader = Grader(
        {"submitted": Frozen("repo", snapshot, snapshot.code_hash)},
        {"repo": task},
        "python:3.11-slim",
        Limits(seconds=4),
    )
    assert grader.score("submitted", "repo").status == status
    detail = grader.details[("submitted", "repo")]
    assert (detail.passed, detail.failed) == counts
    assert not detail.diagnostic_only


def test_snapshot_survives_separate_process_and_rejects_tampering(tmp_path):
    snapshot, _ = repository()
    path = tmp_path / "snapshot.json"
    save_snapshot(snapshot, path)
    script = (
        "from copatch_rl.execution.workspace import load_snapshot; import sys; "
        "print(load_snapshot(sys.argv[1]).code_hash)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == snapshot.code_hash
    assert load_snapshot(path, expected_hash=snapshot.code_hash) == snapshot
    data = json.loads(path.read_bytes())
    data["files"][1][1] = "Zm9yZ2Vk"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        load_snapshot(path)


def test_snapshot_atomic_failure_keeps_previous(tmp_path, monkeypatch):
    snapshot, _ = repository()
    path = tmp_path / "snapshot.json"
    save_snapshot(snapshot, path)
    original = path.read_bytes()

    def fail(*args):
        raise OSError("mock rename failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        save_snapshot(snapshot, path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".snapshot-*")) == []
