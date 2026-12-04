from typing import Any

import pytest
from pydantic import ValidationError

from copatch_rl.contracts import (
    CONTRACT_VERSION,
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    GraderResult,
    MainGeneration,
    PatchArtifact,
    PublicTaskSpec,
    Role,
    SFTSample,
    TaskSpec,
    TesterStatus,
    TopologyErrorType,
    TurnOutcome,
)


def _sample_task() -> TaskSpec:
    return TaskSpec(
        instance_id="pandas-dev__pandas-12345",
        repo="pandas-dev/pandas",
        base_commit="abc123def456",
        problem_statement="Fix DataFrame.merge edge case with empty index.",
        split="train",
        source="swe_gym",
        image_tag="xingyaoww/sweb.eval.x86_64.pandas-12345:latest",
        difficulty=Difficulty.MEDIUM,
        difficulty_basis="patch_size",
        reference_patch="diff --git a/a.py b/a.py\n",
        fail_to_pass=("tests/test_merge.py::test_empty_index",),
        pass_to_pass=("tests/test_merge.py::test_basic",),
    )


def test_task_public_view_excludes_all_host_and_secret_fields() -> None:
    task = _sample_task()
    view = task.public_view()

    assert task.schema_version == CONTRACT_VERSION
    assert type(view) is PublicTaskSpec
    assert set(view.model_dump()) == {"instance_id", "repo", "base_commit", "problem_statement"}
    dumped = view.model_dump_json()
    for secret in ("medium", "patch_size", "diff --git", "test_empty_index", "test_basic"):
        assert secret not in dumped
        assert secret not in repr(task)
    with pytest.raises(ValidationError):
        PublicTaskSpec.model_validate(task)


def test_grader_result_handles_empty_pass_to_pass_and_rejects_inconsistent_receipts() -> None:
    empty_p2p = GraderResult(
        instance_id="repo__1",
        base_commit="abc",
        patch_sha256="deadbeef",
        status="GRADED",
        f2p_passed=2,
        f2p_total=2,
        p2p_passed=0,
        p2p_total=0,
        no_regression_tests=True,
        resolved=True,
    )
    assert empty_p2p.resolved and empty_p2p.no_regression_tests

    # Must flag no_regression_tests=True when p2p_total == 0
    with pytest.raises(ValidationError, match="no_regression_tests"):
        GraderResult.model_validate({**empty_p2p.model_dump(), "no_regression_tests": False})

    # Fault status must never carry test counts or resolved=True
    with pytest.raises(ValidationError, match="must not include test counts"):
        GraderResult(
            instance_id="repo__1",
            base_commit="abc",
            patch_sha256="deadbeef",
            status="DELIVERY_FAULT",
            f2p_passed=0,
            f2p_total=1,
            p2p_passed=0,
            p2p_total=0,
        )
    with pytest.raises(ValidationError, match="cannot be resolved"):
        GraderResult(
            instance_id="repo__1",
            base_commit="abc",
            patch_sha256="deadbeef",
            status="EMPTY_PATCH",
            resolved=True,
        )


def test_turn_outcome_and_episode_identity_contracts() -> None:
    with pytest.raises(ValidationError, match="early stopping requires"):
        TurnOutcome(
            turn=1,
            yaml_parsed=True,
            dag_valid=True,
            num_nodes=3,
            num_edges=2,
            num_steps=3,
            roles=(Role.SEARCHER, Role.CODER, Role.TESTER),
            tester_status=TesterStatus.REGRESSION_FAILED,
            early_stopped=True,
        )

    with pytest.raises(ValidationError, match="error_type"):
        TurnOutcome(turn=1, yaml_parsed=False, dag_valid=False, error_type=TopologyErrorType.NONE)

    patch = PatchArtifact(
        instance_id="repo__1",
        base_commit="abc",
        patch_text="diff --git a/x.py b/x.py\n",
        patch_sha256="hash1",
        is_empty=False,
        changed_files=("x.py",),
        apply_verified=True,
    )
    grade = GraderResult(
        instance_id="repo__1",
        base_commit="abc",
        patch_sha256="hash1",
        status="GRADED",
        f2p_passed=1,
        f2p_total=2,
        p2p_passed=3,
        p2p_total=3,
        resolved=False,
    )
    episode = EpisodeRecord(
        instance_id="repo__1",
        run_id="run-1",
        episode_id="ep-1",
        root_session_id="ep-1-main",
        experiment_group=ExperimentGroup.B4,
        policy_version="b4-v1",
        base_commit="abc",
        ended_by=ErrorCode.MAX_TURNS_REACHED,
        patch=patch,
        grade=grade,
    )
    assert episode.grade is not None

    bad_grade = grade.model_copy(update={"patch_sha256": "wrong-hash"})
    with pytest.raises(ValidationError, match="grade must match"):
        EpisodeRecord.model_validate({**episode.model_dump(), "grade": bad_grade.model_dump()})


def test_sft_sample_enforces_not_executed_for_synthetic() -> None:
    synthetic = SFTSample(
        source="synthetic",
        instance_id="repo__2",
        episode_id="syn-1",
        turn=1,
        visible_context="issue card",
        target_output="diagnosis: ok\n```yaml\nsteps: []\n```",
        difficulty=Difficulty.EASY,
        score_status="not_executed",
        grade=None,
    )
    assert synthetic.grade is None

    with pytest.raises(ValidationError, match="not_executed"):
        SFTSample.model_validate({**synthetic.model_dump(), "score_status": "graded"})

    with pytest.raises(ValidationError, match="official grade receipt"):
        SFTSample(
            source="real_run",
            instance_id="repo__2",
            episode_id="real-1",
            turn=1,
            visible_context="issue card",
            target_output="diagnosis: ok\n```yaml\nsteps: []\n```",
            difficulty=Difficulty.EASY,
            score_status="graded",
            grade=None,
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"old_logprobs": (-1.0,)}, "must have the same length"),
        ({"loss_mask": (True,)}, "must have the same length"),
        ({"old_logprobs": (0.1, -1.0)}, "less than or equal to 0"),
    ],
)
def test_main_generation_rejects_invalid_sampling_data(
    changes: dict[str, Any], message: str
) -> None:
    generation = MainGeneration(
        turn=1,
        input_ids=(1,),
        generated_ids=(2, 3),
        old_logprobs=(-1.0, -1.0),
        loss_mask=(True, False),
        generation_params={"temperature": 1.0, "top_p": 1.0, "top_k": 0},
    )
    with pytest.raises(ValidationError, match=message):
        MainGeneration.model_validate({**generation.model_dump(), **changes})
