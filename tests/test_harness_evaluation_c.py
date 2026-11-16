import pytest

from copatch_rl.contracts import Budget, EpisodeRecord, ErrorCode, RunConfig, TaskSpec
from copatch_rl.harness.evaluation import (
    EpisodeNotSubmitted,
    EvaluationAdapter,
    EvaluationBoundaryError,
    convert_events,
)

runner_module = pytest.importorskip("copatch_rl.evaluation.runner")
trajectory_module = pytest.importorskip("copatch_rl.data.trajectories")
conditions_module = pytest.importorskip("copatch_rl.evaluation.conditions")


def task():
    return TaskSpec(
        task_id="task",
        description="Repair f",
        entrypoint="f",
        allowed_files=("solution.py",),
        public_suite_id="public",
        budget=Budget(
            max_main_steps=10,
            max_sub_calls=3,
            max_public_tests=2,
            max_code_revisions=2,
            max_generated_tokens=100,
            wall_time_seconds=10,
        ),
        split="smoke",
        task_family="function",
        difficulty="easy",
        kind="function",
        source_revision="fixture",
        initial_snapshot="initial",
        private_suite_id="host-only",
    )


def entry(snapshot_hash="hash", allowed_files=("solution.py",)):
    return conditions_module.TaskEntry(
        task_id="task",
        snapshot_hash=snapshot_hash,
        public_suite_hash="public-hash",
        private_suite_hash="private-hash",
        allowed_files=allowed_files,
        image_digest="image-hash",
    )


def condition(*, mode="Local", budget=None, task_entry=None):
    model = conditions_module.ModelSpec(
        model_revision="frozen-sub",
        prompt_hash="prompt",
        temperature=0,
        output_limit=100,
        log_version="log-v1",
    )
    return conditions_module.Condition(
        group="C",
        layer="function",
        mode=mode,
        offline=True,
        main_base="base",
        tokenizer="tokenizer",
        main_lora="sft",
        sft_origin="sft",
        sub_models={role: model for role in ("planner", "coder", "reviewer")},
        tools=("submit",),
        tool_schema_hash="schema",
        budget=budget or task().budget,
        tasks=(task_entry or entry(),),
        seeds=(7,),
        harness_version="harness",
        test_interface_version="test",
        error_rules_hash="errors",
        termination_hash="terminal",
        grader_version="grader",
        statistics_hash="stats",
        decoding_hash="decode",
        entry=conditions_module.Entry(
            owner="B", reference="run_episode", kind="dynamic", availability="mock", evidence=None
        ),
    )


def episode(**changes):
    return EpisodeRecord(
        **{
            "task_id": "task",
            "run_id": "run",
            "episode_id": "e",
            "root_session_id": "s",
            "policy_version": "policy",
            "final_snapshot_id": "submitted",
            "ended_by": ErrorCode.SUBMITTED,
            "cost_usd": 0.0,
            **changes,
        }
    )


def make_adapter(record, sink=None):
    return EvaluationAdapter(
        lambda task, config: record,
        task_resolver=lambda entry: task(),
        config_resolver=lambda condition, seed: RunConfig(
            mode="local", policy_version="policy", seed=seed
        ),
        initial_hash=lambda record: "hash",
        real=lambda record: False,
        failure_sink=sink,
    )


def test_c_runner_consumes_adapter_and_preserves_mock_provenance(tmp_path):
    frozen = condition()
    adapter = make_adapter(episode())
    scored = []

    def score(snapshot, task):
        scored.append((snapshot, task))
        return "TEST_FAILED"

    runner = runner_module.Runner(
        harness=adapter, grader=score, journal=runner_module.Journal(tmp_path / "attempts.jsonl")
    )
    report = runner.run(frozen, "run")
    assert report.mock_rows == 1
    assert report.totals["TEST_FAILED"] == 1
    assert scored == [("submitted", "task")]
    runner.run(frozen, "run")
    assert len(scored) == 1


def test_non_submission_is_retained_without_fake_snapshot_or_grading():
    records = []
    adapter = make_adapter(
        episode(final_snapshot_id=None, ended_by=ErrorCode.BUDGET_EXHAUSTED), records.append
    )
    with pytest.raises(EpisodeNotSubmitted):
        adapter(condition(), entry(), 1)
    assert records[0]["submitted_snapshot_id"] is None
    assert records[0]["terminated_by"] == "BUDGET_EXHAUSTED"
    assert adapter.failures[0].reason == "EPISODE_NOT_SUBMITTED"


def test_unknown_cost_never_becomes_zero():
    adapter = make_adapter(episode(cost_usd=None))
    with pytest.raises(EvaluationBoundaryError):
        adapter(condition(), entry(), 1)
    assert adapter.failures[0].cost_usd is None
    assert adapter.failures[0].reason == "C_OUTCOME_REQUIRES_KNOWN_COST"


def test_initial_snapshot_mismatch_rejected():
    adapter = make_adapter(episode())
    with pytest.raises(EvaluationBoundaryError):
        adapter(condition(), entry(snapshot_hash="wrong"), 1)
    assert adapter.failures[0].reason == "INITIAL_STATE_OR_PROVENANCE_MISMATCH"


def test_harness_exception_is_sanitized_and_retained():
    adapter = make_adapter(episode())

    def broken(task, config):
        raise RuntimeError("private-secret-from-provider")

    adapter.run_episode = broken
    with pytest.raises(EvaluationBoundaryError) as error:
        adapter(condition(), entry(), 1)
    assert "private-secret" not in str(error.value)
    assert adapter.failures[0].reason == "HARNESS_OR_RESOLVER_ERROR"


def test_event_projection_consumed_by_actual_c_validator():
    common = {
        "episode_id": "e",
        "task_id": "t",
        "workspace_id": "w",
        "group_id": None,
        "policy_version": "p",
        "initial_hash": "h",
        "role": "main",
        "code_hash": "h",
        "synthetic": True,
    }
    rows = convert_events(
        [
            {**common, "event_id": "start", "kind": "started", "sequence": 0, "timestamp": 0.0},
            {
                **common,
                "event_id": "a",
                "kind": "action",
                "sequence": 1,
                "timestamp": 1.0,
                "main_generation": {
                    "main_step": 0,
                    "input_ids": [1],
                    "generated_ids": [2],
                    "old_logprobs": [-0.5],
                    "loss_mask": [True],
                    "generation_params": {"temperature": 0.7},
                },
            },
            {
                **common,
                "event_id": "o",
                "kind": "observation",
                "sequence": 2,
                "timestamp": 2.0,
                "action_id": "a",
            },
        ]
    )
    result = trajectory_module.validate(
        rows, {("e", 1): "h", ("e", 2): "h"}, mode="sft", label_ids=["a"]
    )
    assert result.valid
    assert result.synthetic
    assert result.sampling["a"] == "available"


@pytest.mark.parametrize("mismatch", ["mode", "budget", "allowlist"])
def test_frozen_condition_mismatch_is_retained_before_model_calls(mismatch):
    adapter = make_adapter(episode())
    calls = []
    adapter.run_episode = lambda task, config: calls.append((task, config)) or episode()
    frozen, task_entry = condition(), entry()
    expected = ""
    if mismatch == "mode":
        frozen = condition(mode="Hybrid")
        expected = "FROZEN_MODE_MISMATCH"
    elif mismatch == "budget":
        budget = task().budget.model_copy(update={"max_main_steps": 1})
        frozen = condition(budget=budget)
        expected = "FROZEN_BUDGET_MISMATCH"
    else:
        task_entry = entry(allowed_files=("solution.py", "extra.py"))
        frozen = condition(task_entry=task_entry)
        expected = "FROZEN_ALLOWED_FILES_MISMATCH"
    with pytest.raises(EvaluationBoundaryError) as error:
        adapter(frozen, task_entry, 7)
    assert error.value.failure.reason == expected
    assert adapter.failures[0].reason == expected
    assert calls == []
