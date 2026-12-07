"""Dell-only durability and split isolation, using synthetic Train records."""

import json
import runpy
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from copatch_rl.contracts import (
    EpisodeRecord,
    GraderResult,
    MainGeneration,
    PatchArtifact,
    TaskSpec,
    Trajectory,
)
from copatch_rl.training.config import TrainingSettings
from copatch_rl.training.grpo_wire import pack_group, wire_digest
from copatch_rl.training.rollout import RolloutAttempt, RolloutGroup

bridge = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_wave4_bridge.py"))


def _task(i):
    return TaskSpec(
        instance_id=f"toy_train_{i}",
        repo="toy/repo",
        base_commit="base",
        problem_statement="fixture",
        split="train",
        source="local_fixture",
        difficulty="easy",
        difficulty_basis="fixture",
    )


def _group(task, i, version, weights):
    gid = f"g{i:04d}"
    receipts = dict(instance_id=task.instance_id, base_commit=task.base_commit, patch_sha256="p")
    patch = PatchArtifact(**receipts, patch_text="", is_empty=True, apply_verified=True)
    gen = MainGeneration(
        turn=1,
        input_ids=(1,),
        generated_ids=(2,),
        old_logprobs=(-1,),
        loss_mask=(True,),
        generation_params={
            "policy_version": version,
            "weights_digest": weights,
            "temperature": 1.0,
            "old_logprob_source": "sampling_step",
        },
    )
    traces = []
    for j in range(4):
        ep = EpisodeRecord(
            instance_id=task.instance_id,
            run_id="smoke",
            base_commit=task.base_commit,
            episode_id=f"{gid}-{j}",
            root_session_id=f"root-{j}",
            group_id=gid,
            experiment_group="b4",
            policy_version=version,
            ended_by="MAX_TURNS_REACHED",
            patch=patch,
            grade=GraderResult(**receipts, status="EMPTY_PATCH"),
            reward=0.0,
        )
        traces.append(
            Trajectory(episode=ep, base_commit=ep.base_commit, env_seed=42, main_generations=(gen,))
        )
    return RolloutGroup(gid, 4, tuple(RolloutAttempt(t.episode) for t in traces), tuple(traces))


@pytest.mark.parametrize("formal", [False, True])
def test_dell_recovers_lost_committed_reply_and_rebuilds_logs(tmp_path, monkeypatch, formal):
    tasks, settings = [_task(0), _task(1)], TrainingSettings()
    state = dict(
        run_id="smoke",
        cursor=0,
        updates_completed=0,
        policy_version="v0",
        weights_digest="w0",
        reference_digest="ref",
        b3_lora_sha256="b3",
        config_sha256=wire_digest(settings.model_dump(mode="json")),
        last_result=None,
    )
    gate = dict(
        reference_digest="ref",
        reference_weights_digest="ref",
        weights_digest="w0",
        max_abs_logprob_diff=0.0,
        mean_kl=0.0,
        verified_at_cursor=0,
        tokens_checked=4,
        memory={"device": "cpu", "peak_allocated_bytes": 0},
    )
    if formal:
        tasks = bridge["formal_schedule"]([_task(i) for i in range(80)], 42)
        state.update(run_id="formal", formal_120=True)
        env = bridge["run_groups"].__globals__
        monkeypatch.setitem(env, "ensure_train_image", lambda tags, i: {"index": i})
        monkeypatch.setitem(env, "check_d_space", lambda: 30 * 2**30)
    client = Mock(state=state)
    client.zero_step_verify.side_effect = lambda: {**gate, "current_cursor": state["cursor"]}
    client.export_snapshot.return_value = {"path": "gpu/snapshot"}
    sample = Mock(
        side_effect=lambda task, i: _group(
            task, i, state["policy_version"], state["weights_digest"]
        )
    )

    def commit(group, difficulty, cfg):
        i = state["cursor"]
        row = dict(
            group_index=i,
            group_id=group.group_id,
            instance_id=group.trajectories[0].episode.instance_id,
            group_sha256=wire_digest(pack_group(group)),
            reference_digest="ref",
            policy_version_before=state["policy_version"],
            weights_digest_before=state["weights_digest"],
            cursor=i + 1,
            updates_completed=i + 1,
            updated=True,
            policy_version=f"v{i + 1}",
            weights_digest=f"w{i + 1}",
            step_elapsed_s=0.125,
        )
        state.update(
            {
                k: row[k]
                for k in ("cursor", "updates_completed", "policy_version", "weights_digest")
            },
            last_result=row,
        )
        if i == 0:
            raise BrokenPipeError("after atomic GPU commit")
        return row

    client.grpo_step.side_effect = commit

    def run(worker="toy"):
        return bridge["run_groups"](
            client,
            tasks,
            settings,
            sample,
            tmp_path,
            run_id=state["run_id"],
            formal=formal,
            worker=worker,
        )

    with pytest.raises(BrokenPipeError):
        run()
    assert (tmp_path / "g0000.dell.json").is_file()
    assert not (tmp_path / "g0000.receipt.json").exists()

    # A receipt from a different payload must never be reconciled with the pending group.
    valid = state["last_result"]
    state["last_result"] = {**valid, "group_sha256": "from-another-group"}
    with pytest.raises(ValueError, match="receipt"):
        run()
    state["last_result"] = valid
    assert run()["groups_completed"] == len(tasks)
    client.export_snapshot.assert_called_once_with("final" if formal else "smoke-final")
    assert sample.call_count == client.grpo_step.call_count == len(tasks)

    # A crash can leave derived logs torn or absent; the two durable receipts rebuild them.
    metrics, trajectories = (tmp_path / f"grpo_{key}.jsonl" for key in ("metrics", "trajectories"))
    metrics.write_text("torn")
    trajectories.unlink()
    assert run()["updates_completed"] == len(tasks)
    assert sample.call_count == client.grpo_step.call_count == len(tasks)
    assert [json.loads(line)["group_index"] for line in metrics.read_text().splitlines()] == list(
        range(len(tasks))
    )
    rows = [json.loads(line) for line in trajectories.read_text().splitlines()]
    assert len({row["episode_id"] for row in rows}) == len(rows) == 4 * len(tasks)
    with pytest.raises(ValueError, match="different run"):
        run(worker="another")
    # A valid-looking checkpoint from another branch must not truncate already published logs.
    complete_logs = (metrics.read_bytes(), trajectories.read_bytes())
    state["weights_digest"] = "other-branch"
    with pytest.raises(ValueError, match="different checkpoints"):
        run()
    assert complete_logs == (metrics.read_bytes(), trajectories.read_bytes())
    state["weights_digest"] = f"w{len(tasks)}"
    gate["weights_digest"] = "wrong-zero-step"
    with pytest.raises(ValueError, match="zero-step evidence"):
        run()
    assert sample.call_count == client.grpo_step.call_count == len(tasks)


def test_train_grader_extras_stops_before_next_split():
    train = [_task(0), _task(1)]

    class Prefix:
        @contextmanager
        def open(self, **_):
            def rows():
                for task in train:
                    yield json.dumps(
                        {
                            "instance_id": task.instance_id,
                            "base_commit": task.base_commit,
                            "split": "train",
                            "test_patch": "fixture",
                        }
                    )
                raise AssertionError("read beyond Train prefix")

            yield rows()

    extras = bridge["train_extras"](Prefix(), train, train[-1:])
    assert list(extras) == [train[-1].instance_id]
    assert extras[train[-1].instance_id].test_patch == "fixture"


def test_formal_train_schedule_is_two_deterministic_passes():
    import random

    train = [_task(i) for i in range(80)]
    rng = random.Random(42)
    first, second = train.copy(), train.copy()
    rng.shuffle(first)
    rng.shuffle(second)
    actual = bridge["formal_schedule"](train, 42)
    assert actual == first + second[:40]
    assert len({t.instance_id for t in actual}) == 80
    with pytest.raises(ValueError):
        bridge["formal_schedule"](train[:-1] + [train[0]], 42)
    with pytest.raises(ValueError):
        bridge["formal_schedule"](train[:-1] + [train[-1].model_copy(update={"split": "dev"})], 42)


def test_bounded_transport_retries_only():
    retry = bridge["with_reconnect"]
    run = Mock(side_effect=[ConnectionError("EOF"), BrokenPipeError(), {"ok": True}])
    assert retry(run, (0, 0)) == {"ok": True}
    with pytest.raises(ConnectionError):
        retry(Mock(side_effect=ConnectionError()), (0,))
    invalid = Mock(side_effect=ValueError("policy mismatch"))
    with pytest.raises(ValueError, match="policy mismatch"):
        retry(invalid, (0,))
    invalid.assert_called_once()
