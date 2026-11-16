import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from copatch_rl.harness.checkpoints import CheckpointStore
from copatch_rl.harness.events import EventCorruptionError, EventStore
from copatch_rl.harness.state_db import StateDB, canonical_json


def test_event_round_trip_and_metadata_rebuild(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    first = store.append("ep-1", "episode_start", task_id="toy", policy_version="p1")
    store.append("ep-1", "session_start", session_id="main-1", role="main")
    action = store.append("ep-1", "action", session_id="main-1", action={"tool": "read_file"})
    store.append("ep-1", "observation", session_id="main-1", action_id=action["event_id"])
    store.append("ep-1", "session_end", session_id="main-1", status="closed")
    store.append("ep-1", "episode_end", ended_by="SUBMITTED")
    events = store.read("ep-1")
    assert len(events) == 6
    assert events[0] == first
    assert events[1]["previous_checksum"] == first["checksum"]
    assert [event["sequence"] for event in events] == list(range(6))
    assert store.list_episode_ids() == ["ep-1"]

    store.db.claim_run("run-1", "request")
    store.db.register_asset("sub", "revision", "digest", "models/sub")
    with sqlite3.connect(store.db.path) as db:
        db.execute("DELETE FROM event_index")
        db.execute("DELETE FROM sessions")
        db.execute("DELETE FROM episodes")
    store.rebuild_index()
    with sqlite3.connect(store.db.path) as db:
        assert db.execute("SELECT COUNT(*) FROM event_index").fetchone()[0] == 6
        assert db.execute("SELECT task_id, status FROM episodes").fetchone() == ("toy", "SUBMITTED")
        assert db.execute("SELECT role, status FROM sessions").fetchone() == ("main", "closed")
        assert db.execute("SELECT revision FROM asset_registry").fetchone()[0] == "revision"
    assert store.db.get_run("run-1")["status"] == "running"


def test_rebuild_after_database_deletion(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    store.append("ep", "action", code_hash="hash")
    store.db.path.unlink()
    reopened = EventStore(tmp_path)
    reopened.rebuild_index()
    with sqlite3.connect(reopened.db.path) as db:
        assert db.execute("SELECT COUNT(*) FROM event_index").fetchone()[0] == 1


def test_durable_event_survives_index_write_failure(tmp_path: Path, monkeypatch) -> None:
    store = EventStore(tmp_path)

    def broken_index(*args):
        raise sqlite3.OperationalError("simulated index write interruption")

    monkeypatch.setattr(store.db, "index_event", broken_index)
    with pytest.raises(sqlite3.OperationalError):
        store.append("ep", "action", code_hash="hash")
    reopened = EventStore(tmp_path)
    assert len(reopened.read("ep")) == 1
    reopened.append("ep", "observation", action_id=reopened.read("ep")[0]["event_id"])
    with sqlite3.connect(reopened.db.path) as db:
        assert db.execute("SELECT COUNT(*) FROM event_index").fetchone()[0] == 2


@pytest.mark.parametrize("tail", [b'{"event_id":', b"\xe4\xbd", b'{"complete":true}'])
def test_only_unterminated_tail_is_quarantined(tmp_path: Path, tail: bytes) -> None:
    store = EventStore(tmp_path)
    event = store.append("ep", "action")
    path = tmp_path / "traces/ep.jsonl"
    intact = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(tail)
    assert store.read("ep") == [event]
    assert path.read_bytes() == intact
    quarantine = list(path.parent.glob("*.torn-*"))
    assert len(quarantine) == 1 and quarantine[0].read_bytes() == tail
    assert store.append("ep", "observation")["sequence"] == 1


@pytest.mark.parametrize("damage", ["invalid_json", "checksum", "sequence", "chain", "identity"])
def test_complete_corruption_is_preserved_and_rejected(tmp_path: Path, damage: str) -> None:
    store = EventStore(tmp_path)
    store.append("ep", "action")
    store.append("ep", "observation")
    path = tmp_path / "traces/ep.jsonl"
    lines = path.read_bytes().splitlines()
    if damage == "invalid_json":
        lines[0] = b"broken json"
    else:
        event = json.loads(lines[0])
        if damage == "checksum":
            event["kind"] = "tampered"
        elif damage == "sequence":
            event["sequence"] = 7
        elif damage == "chain":
            event["previous_checksum"] = "wrong"
        else:
            event["episode_id"] = "different"
        lines[0] = canonical_json(event)
    corrupted = b"\n".join(lines) + b"\n"
    path.write_bytes(corrupted)
    with pytest.raises(EventCorruptionError):
        store.read("ep")
    with pytest.raises(EventCorruptionError):
        store.append("ep", "action")
    assert path.read_bytes() == corrupted


def test_rebuild_rejects_corruption_without_destroying_old_index(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    store.append("ep", "action")
    path = tmp_path / "traces/ep.jsonl"
    path.write_bytes(b"broken\n")
    with pytest.raises(EventCorruptionError):
        store.rebuild_index()
    with sqlite3.connect(store.db.path) as db:
        assert db.execute("SELECT COUNT(*) FROM event_index").fetchone()[0] == 1


def test_concurrent_event_writers_have_unique_contiguous_sequence(tmp_path: Path) -> None:
    def append(number: int) -> None:
        EventStore(tmp_path).append("ep", "action", number=number)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append, range(32)))
    events = EventStore(tmp_path).read("ep")
    assert [event["sequence"] for event in events] == list(range(32))
    assert {event["number"] for event in events} == set(range(32))
    assert len({event["event_id"] for event in events}) == 32


def test_event_lock_works_across_processes(tmp_path: Path) -> None:
    code = (
        "from pathlib import Path; import sys; "
        "from copatch_rl.harness.events import EventStore; "
        "s=EventStore(Path(sys.argv[1])); "
        "[s.append('ep', 'action', writer=sys.argv[2]) for _ in range(5)]"
    )
    workers = [
        subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(number)])
        for number in range(3)
    ]
    for worker in workers:
        assert worker.wait(timeout=30) == 0
    events = EventStore(tmp_path).read("ep")
    assert [event["sequence"] for event in events] == list(range(15))


@pytest.mark.parametrize("identifier", ["../bad", "/absolute", "", "..", "a/b", "a\\b"])
def test_storage_identifiers_cannot_escape_root(tmp_path: Path, identifier: str) -> None:
    store = EventStore(tmp_path)
    with pytest.raises(ValueError):
        store.append(identifier, "action")
    with pytest.raises(ValueError):
        CheckpointStore(tmp_path / "checkpoints").save(identifier, {})


def test_reserved_fields_and_nonfinite_payload_are_rejected(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    with pytest.raises(ValueError, match="envelope"):
        store.append("ep", "action", sequence=99)
    with pytest.raises(ValueError):
        store.append("ep", "action", cost=float("nan"))
    assert store.read("ep") == []


def test_symlink_storage_file_is_rejected(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    target = tmp_path / "outside"
    target.write_text("do not change")
    (store.traces / "ep.jsonl").symlink_to(target)
    with pytest.raises(ValueError):
        store.append("ep", "action")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    (checkpoints.root / "ep.json").symlink_to(target)
    with pytest.raises(ValueError):
        checkpoints.save("ep", {})
    assert target.read_text() == "do not change"


def test_run_claim_is_atomic_and_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"

    def claim(_: int) -> bool:
        return StateDB(path).claim_run("run-1", "same-fingerprint")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(claim, range(32)))
    assert sum(results) == 1
    reopened = StateDB(path)
    assert reopened.claim_run("run-1", "same-fingerprint") is False
    with pytest.raises(ValueError, match="different request"):
        reopened.claim_run("run-1", "changed-fingerprint")
    assert reopened.get_run("run-1")["status"] == "running"


def test_terminal_run_cannot_be_replaced_or_reexecuted(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.sqlite3")
    assert db.claim_run("run", "fp")
    db.finish_run("run", {"episode_id": "ep", "status": "SUBMITTED"})
    db.finish_run("run", {"status": "SUBMITTED", "episode_id": "ep"})
    assert db.claim_run("run", "fp") is False
    assert db.get_run("run")["result"] == {"episode_id": "ep", "status": "SUBMITTED"}
    with pytest.raises(ValueError):
        db.finish_run("run", {"different": "result"})
    with pytest.raises(ValueError):
        db.fail_run("run", "changed terminal state")
    with pytest.raises(KeyError):
        db.finish_run("missing", {})


def test_failed_run_is_recorded_and_does_not_reset_claim(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.sqlite3")
    db.claim_run("run", "fp")
    db.fail_run("run", "MODEL_ERROR")
    db.fail_run("run", "MODEL_ERROR")
    assert db.get_run("run")["error"] == "MODEL_ERROR"
    assert db.claim_run("run", "fp") is False


def test_explicit_resume_can_replace_only_a_paused_result(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.sqlite3")
    db.claim_run("run", "fp")
    db.finish_run("run", {"episode_id": "run", "paused": True})
    result = {"episode_id": "run", "ended_by": "SUBMITTED"}
    with pytest.raises(ValueError, match="terminal"):
        db.finish_run("run", result)
    db.finish_run("run", result, resumed=True)
    assert db.get_run("run")["result"] == result
    assert db.claim_run("run", "fp") is False
    with pytest.raises(ValueError, match="terminal"):
        db.finish_run("run", {"episode_id": "run", "paused": True}, resumed=True)


def test_migrates_empty_database_once_and_rejects_future_version(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 0")
    StateDB(path)
    StateDB(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 1
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"episodes", "sessions", "event_index", "asset_registry", "runs"} <= names
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(ValueError, match="unsupported"):
        StateDB(path)


def test_checkpoint_round_trip_and_atomic_replace(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    state = {"budget": {"steps": 3}, "files": {"solution.py": "print('你好')"}, "pending": None}
    digest = store.save("ep", state)
    assert len(digest) == 64
    assert CheckpointStore(tmp_path).load("ep") == state
    store.save("ep", {"budget": {"steps": 2}})
    assert store.load("ep") == {"budget": {"steps": 2}}
    assert not list(tmp_path.glob(".checkpoint-*"))
    if os.name != "nt":
        assert (tmp_path / "ep.json").stat().st_mode & 0o777 == 0o600


def test_checkpoint_invalid_replacement_leaves_previous_state(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    store.save("ep", {"good": True})
    with pytest.raises(ValueError):
        store.save("ep", {"cost": float("inf")})
    assert store.load("ep") == {"good": True}


@pytest.mark.parametrize("damage", ["state", "episode", "schema", "json"])
def test_checkpoint_tampering_is_rejected(tmp_path: Path, damage: str) -> None:
    store = CheckpointStore(tmp_path)
    store.save("ep", {"budget": 3})
    path = tmp_path / "ep.json"
    payload = json.loads(path.read_bytes())
    if damage == "state":
        payload["state"]["budget"] = 999
    elif damage == "episode":
        payload["episode_id"] = "other"
    elif damage == "schema":
        payload["schema_version"] = 99
    if damage == "json":
        path.write_bytes(b'{"truncated":')
    else:
        path.write_bytes(canonical_json(payload))
    with pytest.raises(ValueError):
        store.load("ep")


def test_event_checksum_is_independently_recomputable(tmp_path: Path) -> None:
    event = EventStore(tmp_path).append("ep", "action", text="unicode: 中文")
    checksum = event.pop("checksum")
    assert hashlib.sha256(canonical_json(event)).hexdigest() == checksum


def test_session_reuse_and_bad_metadata_rejected_before_append(tmp_path: Path) -> None:
    store = EventStore(tmp_path)
    store.append("first", "session_start", session_id="session", role="main")
    with pytest.raises(ValueError, match="different episode"):
        store.append("second", "session_start", session_id="session")
    with pytest.raises(ValueError, match="metadata"):
        store.append("second", "episode_start", task_id={"invalid": "type"})
    assert store.read("second") == []


def test_checkpoint_failed_replace_keeps_previous_file(tmp_path: Path, monkeypatch) -> None:
    store = CheckpointStore(tmp_path)
    store.save("ep", {"step": 1})

    def interrupted_replace(*args):
        raise OSError("simulated interrupted replace")

    monkeypatch.setattr("copatch_rl.harness.checkpoints.os.replace", interrupted_replace)
    with pytest.raises(OSError, match="interrupted"):
        store.save("ep", {"step": 2})
    assert store.load("ep") == {"step": 1}
    assert not list(tmp_path.glob(".checkpoint-*"))
