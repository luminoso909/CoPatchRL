import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from copatch_rl.app.cli import main, resume
from copatch_rl.app.demo import CORRECT, DemoClient, build_demo
from copatch_rl.app.service import RunService
from copatch_rl.harness.events import EventStore
from copatch_rl.harness.state_db import StateDB
from copatch_rl.harness.workflow import EpisodePaused, EpisodeRunner


@pytest.mark.parametrize("path", ["direct", "repair"])
@pytest.mark.parametrize("workflow", ["dynamic", "fixed", "single"])
def test_demo_paths_submit_and_remain_synthetic(tmp_path: Path, path: str, workflow: str) -> None:
    service = RunService(tmp_path)
    try:
        result = service.submit("demo", {"path": path, "workflow": workflow}, background=False)
        assert result["status"] == "completed"
        assert result["result"]["ended_by"] == "SUBMITTED"
        assert result["result"]["grade"] is None
        inspected = service.inspect("demo")
        assert inspected["checkpoint_sources"]["solution.py"] == CORRECT
        actions = [event for event in inspected["events"] if event["kind"] == "action"]
        assert actions and all(event["synthetic"] for event in actions)
        assert all(event["main_generation"] is None for event in actions)
        serialized = json.dumps(inspected)
        assert "host-only-demo-ungraded" not in serialized
        if path == "repair":
            observations = [
                event for event in inspected["events"] if event["kind"] == "observation"
            ]
            assert any(
                event["observation"]["error_code"] == "TEST_FAILED" for event in observations
            )
    finally:
        service.close()


def test_service_request_claim_survives_refresh_and_restart(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        service.submit("same", {"path": "direct"}, background=False)
        before = EventStore(tmp_path).read("same")
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda _: service.submit("same", {"path": "direct"}), range(8)))
        assert all(row["status"] == "completed" for row in rows)
        assert EventStore(tmp_path).read("same") == before
        with pytest.raises(ValueError, match="different request"):
            service.submit("same", {"path": "repair"})
    finally:
        service.close()
    reopened = RunService(tmp_path)
    try:
        assert reopened.submit("same", {"path": "direct"})["status"] == "completed"
        assert EventStore(tmp_path).read("same") == before
    finally:
        reopened.close()


def test_resume_continues_committed_boundary_and_is_terminal_idempotent(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        result = service.submit(
            "paused", {"path": "repair", "pause_after_steps": 3}, background=False
        )
        assert result["result"]["paused"] is True
    finally:
        service.close()
    result = resume(tmp_path, "paused")
    assert result["ended_by"] == "SUBMITTED"
    assert StateDB(tmp_path / "app.sqlite3").get_run("paused")["result"] == result
    events = EventStore(tmp_path).read("paused")
    assert resume(tmp_path, "paused") == result
    assert EventStore(tmp_path).read("paused") == events


def test_resume_reconciles_running_claim_and_can_pause_again(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    request = {"path": "repair", "workflow": "dynamic"}
    try:
        service.db.claim_run("crashed", "original-request")
        service.requests.save("crashed", {"descriptor": service.descriptor, "request": request})
        runtime, task, config = build_demo(tmp_path, "crashed", "repair")
        with pytest.raises(EpisodePaused):
            EpisodeRunner(runtime).run_episode(
                task, config, episode_id="crashed", pause_after_steps=1
            )
        # Simulate a process ending after its checkpoint but before request status persistence.
        assert service.db.get_run("crashed")["status"] == "running"
    finally:
        service.close()
    assert resume(tmp_path, "crashed", pause_after_steps=2)["paused"]
    db = StateDB(tmp_path / "app.sqlite3")
    assert db.get_run("crashed")["result"] == {"episode_id": "crashed", "paused": True}
    record = resume(tmp_path, "crashed")
    assert record["ended_by"] == "SUBMITTED"
    assert db.get_run("crashed")["status"] == "completed"
    assert db.get_run("crashed")["result"] == record


def test_failed_resume_preserves_existing_terminal_request(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        service.submit("terminal", {}, background=False)
        before = service.db.get_run("terminal")
    finally:
        service.close()
    EventStore(tmp_path).append("terminal", "unexpected-event")
    with pytest.raises(ValueError, match="terminal checkpoint"):
        resume(tmp_path, "terminal")
    assert StateDB(tmp_path / "app.sqlite3").get_run("terminal") == before


def test_factory_error_is_safe_and_durable(tmp_path: Path) -> None:
    def broken(run_id, request):
        raise RuntimeError("SECRET API KEY must never appear")

    service = RunService(tmp_path, factory=broken)
    try:
        row = service.submit("failed", {}, background=False)
        assert row["status"] == "failed"
        assert row["error"] == "RuntimeError"
        assert "SECRET" not in json.dumps(service.inspect("failed"))
    finally:
        service.close()


def test_cli_demo_inspect_and_duplicate_do_not_reexecute(tmp_path: Path, capsys) -> None:
    arguments = ["demo", "--artifacts", str(tmp_path), "--run-id", "cli", "--path", "repair"]
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["record"]["ended_by"] == "SUBMITTED"
    before = EventStore(tmp_path).read("cli")
    assert main(arguments) == 0
    capsys.readouterr()
    assert main(["inspect", "cli", "--artifacts", str(tmp_path)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["event_count"] == len(before)
    assert EventStore(tmp_path).read("cli") == before


def test_module_entrypoint_runs_in_fresh_process(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "copatch_rl.app",
            "demo",
            "--artifacts",
            str(tmp_path),
            "--run-id",
            "module",
            "--workflow",
            "single",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["record"]["ended_by"] == "SUBMITTED"


def test_bad_cli_path_is_reported_without_raw_error(tmp_path: Path, capsys) -> None:
    assert main(["inspect", "../escape", "--artifacts", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "ValueError"}


def test_demo_client_inputs_are_fresh_across_episodes(tmp_path: Path) -> None:
    first, _, _ = build_demo(tmp_path, "first")
    second, _, _ = build_demo(tmp_path, "second")
    assert first.main_client is not second.main_client
    assert first.backend is not second.backend


def test_request_cannot_supply_files_or_model_configuration(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        with pytest.raises(ValueError):
            service.submit("bad", {"factory": "os:system"})
        with pytest.raises(ValueError):
            service.submit("bad", {"path": "../../secrets"})
        assert service.db.get_run("bad") is None
    finally:
        service.close()


@pytest.mark.parametrize("run_id", ["a" * 97, "dotted.id", "_leading", "../escape"])
def test_invalid_run_id_is_rejected_before_claim_or_factory(tmp_path: Path, run_id: str) -> None:
    calls = []
    service = RunService(tmp_path, factory=lambda *args: calls.append(args))
    try:
        with pytest.raises(ValueError, match="run ID"):
            service.submit(run_id, {}, background=False)
        assert calls == []
        assert EventStore(tmp_path).list_episode_ids() == []
    finally:
        service.close()


def test_longest_run_id_leaves_room_for_session_suffixes(tmp_path: Path) -> None:
    service = RunService(tmp_path)
    try:
        result = service.submit("a" * 96, {"path": "repair"}, background=False)
        assert result["result"]["ended_by"] == "SUBMITTED"
    finally:
        service.close()


def test_resume_waits_for_running_model_before_reading_checkpoint(tmp_path: Path, monkeypatch):
    entered, release, resume_started = Event(), Event(), Event()
    original = DemoClient.generate_limited

    def blocked(self, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(10), "test did not release the provider"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DemoClient, "generate_limited", blocked)
    service = RunService(tmp_path)

    def concurrent_resume():
        resume_started.set()
        return resume(tmp_path, "active")

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            service.submit("active", {"path": "repair"})
            assert entered.wait(5)
            pending = pool.submit(concurrent_resume)
            assert resume_started.wait(5)
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.1)
            release.set()
            record = pending.result(timeout=10)
            assert record["ended_by"] == "SUBMITTED"
            events = EventStore(tmp_path).read("active")
            assert not any(event["kind"] == "host_error" for event in events)
            assert sum(event["kind"] == "episode_start" for event in events) == 1
            assert sum(event["kind"] == "episode_end" for event in events) == 1
        finally:
            release.set()
            service.close()
