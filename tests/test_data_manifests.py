"""Provenance-bound asset records, with no formal asset download."""

import hashlib
import json
from pathlib import Path

import pytest

from copatch_rl.contracts import EpisodeRecord, MainGeneration, Observation, Trajectory
from copatch_rl.data.manifests import FileReference, build_manifest, verify_manifest


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(tmp_path):
    task = json.loads(
        (Path(__file__).parents[1] / "examples/dev/count_positive/task.json").read_bytes()
    )
    task["split"] = "train"
    write_rows(tmp_path / "tasks.jsonl", [task])
    manifest = build_manifest(
        tmp_path,
        ("tasks.jsonl",),
        kind="task",
        source="handwritten",
        revision="fixture-v1",
        license_id="test",
        provenance="synthetic",
        split="train",
    )
    task_path = tmp_path / "tasks.manifest.json"
    task_path.write_text(manifest.model_dump_json())
    generation = {
        "main_step": 0,
        "input_ids": [1, 2],
        "generated_ids": [3, 4],
        "loss_mask": [True, False],
    }
    event = {
        "event_id": "main-0",
        "kind": "action",
        "episode_id": "ep",
        "payload": {
            "task_id": task["task_id"],
            "role": "main",
            "synthetic": True,
            "teacher_model_id": "random",
            "teacher_revision": "fixture-v1",
            "tokenizer_revision": "tok-v1",
            "policy_version": "teacher-v1",
            "main_generation": generation,
        },
    }
    write_rows(tmp_path / "events.jsonl", [event])
    decision = {
        "schema_version": 1,
        "task_id": task["task_id"],
        "episode_id": "ep",
        "split": "train",
        "policy_version": "teacher-v1",
        "tokenizer_revision": "tok-v1",
        "role": "main",
        **generation,
        "teacher_model_id": "random",
        "teacher_revision": "fixture-v1",
        "event_file": "events.jsonl",
        "event_sha256": hashlib.sha256((tmp_path / "events.jsonl").read_bytes()).hexdigest(),
        "event_id": "main-0",
        "acceptance": "accepted",
        "acceptance_reason": "fixture checked",
        "provenance": "synthetic",
    }
    write_rows(tmp_path / "sft.jsonl", [decision])
    reference = FileReference(
        path=task_path.name, sha256=hashlib.sha256(task_path.read_bytes()).hexdigest()
    )
    sft = build_manifest(
        tmp_path,
        ("sft.jsonl",),
        kind="sft",
        source="handwritten",
        revision="fixture-v1",
        license_id="test",
        provenance="synthetic",
        split="train",
        task_manifest=reference,
    )
    path = tmp_path / "sft.manifest.json"
    path.write_text(sft.model_dump_json())
    return path, decision, event


def test_sft_manifest_counts_and_explicit_provenance(tmp_path):
    path, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="opt-in"):
        verify_manifest(path)
    manifest = verify_manifest(path, expected_kind="sft", allow_synthetic=True)
    assert (
        manifest.task_count,
        manifest.trajectory_count,
        manifest.decision_count,
        manifest.valid_main_tokens,
    ) == (1, 1, 1, 1)


@pytest.mark.parametrize(
    "change",
    ["payload", "event", "task_split", "mask", "teacher", "duplicate", "policy", "tokenizer"],
)
def test_manifest_detects_tampering_and_untraceable_labels(tmp_path, change):
    path, decision, event = fixture(tmp_path)
    data = json.loads(path.read_bytes())
    if change == "payload":
        (tmp_path / "sft.jsonl").write_text("{}\n")
    elif change == "event":
        (tmp_path / "events.jsonl").write_text("{}\n")
    elif change == "task_split":
        task_path = tmp_path / "tasks.manifest.json"
        task_data = json.loads(task_path.read_bytes())
        task_data["split"] = "test"
        task_path.write_text(json.dumps(task_data))
        data["task_manifest"]["sha256"] = hashlib.sha256(task_path.read_bytes()).hexdigest()
    else:
        if change == "mask":
            decision["loss_mask"] = [False, True]
        elif change == "teacher":
            decision["teacher_revision"] = "unrecorded"
        elif change == "policy":
            decision["policy_version"] = "unrecorded"
        elif change == "tokenizer":
            decision["tokenizer_revision"] = "unrecorded"
        rows = [decision, decision] if change == "duplicate" else [decision]
        write_rows(tmp_path / "sft.jsonl", rows)
        data["files"][0]["sha256"] = hashlib.sha256(
            (tmp_path / "sft.jsonl").read_bytes()
        ).hexdigest()
        data["files"][0]["rows"] = len(rows)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_manifest(path, allow_synthetic=True)


def test_manifest_rejects_path_escape_and_wrong_kind(tmp_path):
    path, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="kind"):
        verify_manifest(path, expected_kind="grpo", allow_synthetic=True)
    data = json.loads(path.read_bytes())
    data["files"][0]["path"] = "../sft.jsonl"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unsafe"):
        verify_manifest(path, allow_synthetic=True)


def grpo_fixture(tmp_path):
    fixture(tmp_path)
    task_path = tmp_path / "tasks.manifest.json"
    task = json.loads((tmp_path / "tasks.jsonl").read_text())
    generation = MainGeneration(
        main_step=0,
        input_ids=(1,),
        generated_ids=(2,),
        old_logprobs=(-1.0,),
        loss_mask=(True,),
        generation_params={},
    )
    observation = Observation(
        status="ok", summary="fixture", code_hash="sha256:source", remaining_steps=1, elapsed_ms=1
    )
    rows = []
    for index in range(4):
        episode_id = f"ep-{index}"
        trajectory = Trajectory(
            episode=EpisodeRecord(
                task_id=task["task_id"],
                run_id="run",
                episode_id=episode_id,
                root_session_id=episode_id,
                group_id="group",
                policy_version="old-policy",
                ended_by="BUDGET_EXHAUSTED",
            ),
            initial_snapshot=task["initial_snapshot"],
            env_seed=0,
            main_generations=(generation,),
            observations=(observation,),
        )
        identity = dict(
            workspace_id=episode_id,
            task_id=task["task_id"],
            policy_version="old-policy",
            synthetic=True,
            initial_hash=task["initial_snapshot"],
            group_id="group",
            role="main",
        )
        events = [
            {
                "event_id": "start",
                "kind": "episode_start",
                "episode_id": episode_id,
                **identity,
                "env_seed": 0,
            },
            {
                "event_id": "action",
                "kind": "action",
                "episode_id": episode_id,
                **identity,
                "main_generation": generation.model_dump(mode="json"),
            },
            {
                "event_id": "obs",
                "kind": "observation",
                "episode_id": episode_id,
                **identity,
                "action_id": "action",
                "observation": observation.model_dump(mode="json"),
            },
            {
                "event_id": "end",
                "kind": "episode_end",
                "episode_id": episode_id,
                "record": trajectory.episode.model_dump(mode="json"),
            },
        ]
        event_path = tmp_path / f"events-{index}.jsonl"
        write_rows(event_path, events)
        host_path = tmp_path / f"host-{index}.json"
        host_path.write_text(trajectory.episode.model_dump_json())
        rows.append(
            {
                "trajectory": trajectory.model_dump(mode="json"),
                "provenance": "synthetic",
                "event_file": event_path.name,
                "event_sha256": hashlib.sha256(event_path.read_bytes()).hexdigest(),
                "host_record_file": host_path.name,
                "host_record_sha256": hashlib.sha256(host_path.read_bytes()).hexdigest(),
            }
        )
    payload = tmp_path / "grpo.jsonl"
    write_rows(payload, rows)
    reference = FileReference(
        path=task_path.name, sha256=hashlib.sha256(task_path.read_bytes()).hexdigest()
    )
    manifest = build_manifest(
        tmp_path,
        (payload.name,),
        kind="grpo",
        source="fixture",
        revision="v1",
        license_id="test",
        provenance="synthetic",
        split="train",
        task_manifest=reference,
    )
    path = tmp_path / "grpo.manifest.json"
    path.write_text(manifest.model_dump_json())
    return path, payload, rows, reference


@pytest.mark.parametrize("change", ["logprob", "terminal", "grade", "seed", "models"])
def test_grpo_manifest_binds_original_events_group_and_task(tmp_path, change):
    path, payload, rows, reference = grpo_fixture(tmp_path)
    verified = verify_manifest(path, allow_synthetic=True)
    assert (verified.task_count, verified.trajectory_count, verified.valid_main_tokens) == (1, 4, 4)
    episode = rows[0]["trajectory"]["episode"]
    if change == "logprob":
        rows[0]["trajectory"]["main_generations"][0]["old_logprobs"] = [-5.0]
    elif change == "terminal":
        episode["ended_by"] = "SUBMITTED"
        episode["final_snapshot_id"] = "fabricated"
    elif change == "grade":
        episode["reward"] = 1.0
    elif change == "seed":
        rows[0]["trajectory"]["env_seed"] = 9
    else:
        episode["model_revisions"] = {"main": "arbitrary-model"}
    write_rows(payload, rows)
    updated = build_manifest(
        tmp_path,
        (payload.name,),
        kind="grpo",
        source="fixture",
        revision="v1",
        license_id="test",
        provenance="synthetic",
        split="train",
        task_manifest=reference,
    )
    path.write_text(updated.model_dump_json())
    with pytest.raises(ValueError):
        verify_manifest(path, allow_synthetic=True)


def test_grpo_accepts_host_group_and_rejects_duplicate_episode_evidence(tmp_path):
    path, payload, rows, _ = grpo_fixture(tmp_path)
    host = tmp_path / rows[0]["host_record_file"]
    episode = rows[0]["trajectory"]["episode"]
    for attempts in ([{"episode": episode}], [{"episode": episode}, {"episode": episode}]):
        host.write_text(json.dumps({"attempts": attempts, "trajectories": []}))
        rows[0]["host_record_sha256"] = hashlib.sha256(host.read_bytes()).hexdigest()
        write_rows(payload, rows)
        manifest = json.loads(path.read_bytes())
        manifest["files"][0]["sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
        if len(attempts) == 1:
            verify_manifest(path, allow_synthetic=True)
        else:
            with pytest.raises(ValueError, match="uniquely"):
                verify_manifest(path, allow_synthetic=True)


def test_task_reference_requires_immutable_content_hash(tmp_path):
    fixture(tmp_path)
    task = json.loads((tmp_path / "tasks.jsonl").read_text())
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task))
    row = {
        "task_id": task["task_id"],
        "task": path.name,
        "task_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    write_rows(tmp_path / "refs.jsonl", [row])
    manifest = build_manifest(
        tmp_path,
        ("refs.jsonl",),
        kind="task",
        source="fixture",
        revision="v1",
        license_id="test",
        provenance="synthetic",
        split="train",
    )
    registration = tmp_path / "refs.manifest.json"
    registration.write_text(manifest.model_dump_json())
    verify_manifest(registration, allow_synthetic=True)
    task["split"] = "test"
    path.write_text(json.dumps(task))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_manifest(registration, allow_synthetic=True)
