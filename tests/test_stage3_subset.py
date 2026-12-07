from pathlib import Path
from types import SimpleNamespace

import pytest

from copatch_rl import pipelines
from copatch_rl.contracts import (
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    GraderResult,
    PatchArtifact,
    RunConfig,
    TaskSpec,
    TurnOutcome,
)


def test_single_task_batches_keep_full_identity_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [
        TaskSpec(
            instance_id=key,
            repo="fixture/repo",
            base_commit="abc123",
            problem_statement="Fixture",
            split="dev",
            source="local_fixture",
            difficulty=Difficulty.EASY,
            difficulty_basis="fixture",
        )
        for key in ("first", "second")
    ]
    config = RunConfig(experiment_group=ExperimentGroup.B0, policy_version="test")
    calls = []

    def fake_episode(task, config, workspace, *, episode_id, run_id, **kwargs):
        calls.append((task.instance_id, episode_id))
        patch = PatchArtifact(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_text="broken candidate" if task.instance_id == "second" else "",
            patch_sha256="fixture",
            is_empty=task.instance_id != "second",
            apply_verified=True,
        )
        return SimpleNamespace(
            episode=EpisodeRecord(
                instance_id=task.instance_id,
                base_commit=task.base_commit,
                run_id=run_id,
                episode_id=episode_id,
                root_session_id=episode_id,
                experiment_group=config.experiment_group,
                policy_version=config.policy_version,
                ended_by=ErrorCode.MAX_TURNS_REACHED,
                turns=(
                    TurnOutcome(turn=1, yaml_parsed=True, dag_valid=True, num_nodes=2, num_steps=2),
                ),
                patch=patch,
            )
        )

    def grade(patch):
        return GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="EMPTY_PATCH" if patch.is_empty else "CANDIDATE_ERROR",
        )

    monkeypatch.setattr(pipelines, "run_episode", fake_episode)

    def run(key=None):
        return pipelines.run_batch_evaluation(
            tasks,
            config=config,
            run_id="dev",
            workspace_factory=lambda *_: SimpleNamespace(root=tmp_path),
            sub_model=SimpleNamespace(name="fixture"),
            grade=grade,
            output_dir=tmp_path,
            reclaim_workspaces=False,
            only_instance_id=key,
        )

    with pytest.raises(ValueError, match="unknown"):
        run("unknown")
    partial = run("second")
    assert partial["completed"] == 1
    assert partial["total"] == 2
    assert partial["summary"]["valid_grade_coverage"] == 0.5
    assert partial["summary"]["ungraded_tasks"] == [
        {"instance_id": "first", "reason": "missing_episode"}
    ]
    run("second")
    run("first")
    full = run()
    assert calls == [("second", "dev-002"), ("first", "dev-001")]
    assert full["run_identity"] == partial["run_identity"]
    assert full["run_identity"]["task_ids_sha256"] == pipelines.task_list_sha256(tasks)
    assert full["completed"] == 2
    assert full["summary"]["valid_grade_coverage"] == 1.0
    assert full["summary"]["candidate_error_count"] == 1
    assert full["summary"]["infra_error_count"] == 0
    assert full["summary"]["mean_f2p_rate"] == 0.0
