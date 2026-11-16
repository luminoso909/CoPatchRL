import json

import pytest

from copatch_rl.contracts import (
    Action,
    Budget,
    ErrorCode,
    MainGeneration,
    ModelResponse,
    Role,
    RunConfig,
    TaskSpec,
    TokenUsage,
)
from copatch_rl.harness.fixtures import FixtureBackend
from copatch_rl.harness.workflow import (
    EpisodePaused,
    EpisodeRunner,
    Runtime,
    bind_runtime,
    run_episode,
)


def task(**limits):
    defaults = dict(
        max_main_steps=16,
        max_sub_calls=5,
        max_public_tests=3,
        max_code_revisions=3,
        max_generated_tokens=1000,
        wall_time_seconds=60,
    )
    defaults.update(limits)
    return TaskSpec(
        task_id="task",
        description="Set value to 2",
        entrypoint="value",
        allowed_files=("solution.py",),
        public_suite_id="public",
        budget=Budget(**defaults),
        split="smoke",
        task_family="handwritten",
        difficulty="tiny",
        kind="function",
        source_revision="fixture-v1",
        initial_snapshot="HOST_INITIAL_SECRET",
        private_suite_id="HOST_PRIVATE_SECRET",
    )


CONFIG = RunConfig(mode="local", policy_version="fixture-policy", seed=42)


def patch(before=0, after=2):
    return (
        f"--- a/solution.py\n+++ b/solution.py\n@@ -1 +1 @@\n-value = {before}\n+value = {after}\n"
    )


def act(tool, **args):
    return (tool, args)


DIRECT = [
    act("call_coder", instruction="Fix", files=["solution.py"]),
    act("apply_patch", path="solution.py", patch=patch()),
    act("run_public_tests", test_suite_id="public"),
    act("submit", reason="Done"),
]


class ScriptClient:
    synthetic = True

    def __init__(self, actions, *, tokens=3, sampling=False):
        self.actions, self.tokens, self.sampling = actions, tokens, sampling
        self.calls = []

    def generate_limited(
        self, role, messages, tools, config, trace_ctx, *, max_output_tokens, timeout
    ):
        self.calls.append((role, messages, tools, max_output_tokens, timeout))
        action, text = None, ""
        if tools:
            item = self.actions[trace_ctx.main_step]
            if isinstance(item, Exception):
                raise item
            if item is not None:
                name, arguments = item
                arguments = dict(arguments)
                if name == "call_reviewer":
                    arguments["code_hash"] = json.loads(messages[2].content)["current_code_hash"]
                action = Action(tool_name=name, arguments=arguments, main_step=trace_ctx.main_step)
        elif role == Role.CODER:
            files = json.loads(messages[-1].content)["files"]
            current = int(files["solution.py"].strip().split("=")[1])
            text = json.dumps({"path": "solution.py", "patch": patch(current, 2)})
        else:
            text = "Use public evidence."
        generation = None
        if self.sampling and role == Role.MAIN:
            generation = MainGeneration(
                main_step=trace_ctx.main_step,
                input_ids=(1,),
                generated_ids=(2,),
                old_logprobs=(-0.5,),
                loss_mask=(True,),
                generation_params={"temperature": 1, "grpo_eligible": True},
            )
        return ModelResponse(
            requested_model="fixture",
            returned_model="fixture",
            model_revision="v1",
            action=action,
            text=text,
            stop_reason="stop",
            elapsed_ms=0,
            usage=TokenUsage(input_tokens=5, output_tokens=self.tokens),
            main_generation=generation,
        )


def setup(tmp_path, actions=DIRECT, *, workflow="dynamic", results=("SUCCESS",), client=None):
    client = client or ScriptClient(actions)
    backend = FixtureBackend({"solution.py": "value = 0\n"}, task_id="task", public_results=results)
    runtime = Runtime(
        client,
        {r: client for r in (Role.PLANNER, Role.CODER, Role.REVIEWER)},
        backend,
        tmp_path,
        workflow=workflow,
    )
    return EpisodeRunner(runtime), client, backend


def test_dynamic_direct_and_real_source_hash(tmp_path):
    runner, client, backend = setup(tmp_path)
    initial = backend.code_hash()
    with bind_runtime(runner.runtime):
        record = run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert record.grade is None and record.reward is None
    assert backend.files == {"solution.py": "value = 2\n"}
    assert backend.code_hash() != initial
    events = runner.events.read(record.episode_id)
    actions = [e for e in events if e["kind"] == "action"]
    observations = [e for e in events if e["kind"] == "observation"]
    assert len(actions) == len(observations) == 4
    assert {e["action_id"] for e in observations} == {e["event_id"] for e in actions}
    for _, messages, *_ in client.calls:
        text = str(messages)
        assert "HOST_PRIVATE_SECRET" not in text and "HOST_INITIAL_SECRET" not in text
    assert actions[2]["code_hash"] == backend.code_hash()
    assert actions[2]["visible_observation_ids"] == [observations[1]["event_id"]]
    with pytest.raises(ValueError, match="synthetic|grouped"):
        runner.trajectory(record.episode_id)


def test_dynamic_feedback_driven_repair(tmp_path):
    actions = [
        DIRECT[0],
        act("apply_patch", path="solution.py", patch=patch(0, 1)),
        DIRECT[2],
        act("call_reviewer", code_hash="filled-at-call", focus="Find fault"),
        DIRECT[0],
        act("apply_patch", path="solution.py", patch=patch(1, 2)),
        DIRECT[2],
        DIRECT[3],
    ]
    runner, client, backend = setup(tmp_path, actions, results=("TEST_FAILED", "SUCCESS"))
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert backend.files["solution.py"] == "value = 2\n"
    assert any(r == Role.REVIEWER for r, *_ in client.calls)
    assert any(o.error_code == ErrorCode.TEST_FAILED for o in runner.observations)
    delegated = [
        json.loads(messages[-1].content)
        for role, messages, *_ in client.calls
        if role == Role.REVIEWER
    ]
    evidence = delegated[0]["public_evidence"]
    assert any(e["observation"]["error_code"] == "TEST_FAILED" for e in evidence)
    assert all(e["observation"]["code_hash"] == delegated[0]["code_hash"] for e in evidence)


@pytest.mark.parametrize("workflow", ["fixed", "single"])
def test_baselines_reuse_backend_without_dynamic_main(tmp_path, workflow):
    actions = [act("apply_patch", path="solution.py", patch=patch()), DIRECT[2], DIRECT[3]]
    runner, client, _ = setup(tmp_path, actions, workflow=workflow, results=("SUCCESS", "SUCCESS"))
    result = runner.run_episode(task(), CONFIG)
    assert result.ended_by == ErrorCode.SUBMITTED
    assert all(role != Role.MAIN for role, *_ in client.calls)
    if workflow == "single":
        assert all(
            not any(t.value.startswith("call_") for t in tools) for _, _, tools, *_ in client.calls
        )


@pytest.mark.parametrize(
    "limits",
    [
        {"max_main_steps": 1},
        {"max_sub_calls": 0},
        {"max_code_revisions": 0},
        {"max_public_tests": 0},
        {"max_generated_tokens": 2},
    ],
)
def test_all_resource_budgets_terminate(tmp_path, limits):
    runner, _, _ = setup(tmp_path)
    record = runner.run_episode(task(**limits), CONFIG)
    assert record.ended_by == ErrorCode.BUDGET_EXHAUSTED
    assert record.final_snapshot_id is None


def test_no_private_or_unknown_tool_registered(tmp_path):
    with pytest.raises(Exception):
        Action(tool_name="score_private", arguments={}, main_step=0)
    runner, _, backend = setup(tmp_path, [act("read_file", path="../secret"), DIRECT[3]])
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert runner.observations[0].error_code == ErrorCode.PERMISSION_DENIED
    assert backend.files == {"solution.py": "value = 0\n"}


@pytest.mark.parametrize(
    "action,reason",
    [
        (None, ErrorCode.INVALID_ACTION),
        (RuntimeError("secret API credential"), ErrorCode.MODEL_ERROR),
    ],
)
def test_model_failures_preserve_record_without_sensitive_exception(tmp_path, action, reason):
    client = ScriptClient([action], sampling=True)
    runner, _, _ = setup(tmp_path, [action], client=client)
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == reason
    assert "secret API credential" not in str(runner.events.read(record.episode_id))
    if action is None:
        assert len(runner.generations) == 1


@pytest.mark.parametrize(
    "result",
    [
        {"status": "SUCCESS", "code_hash": None},
        {"status": "SUCCESS", "code_hash": "wrong-hash"},
        {"status": "SUCCESS", "data": {"diagnostic_only": True}},
    ],
)
def test_untrusted_public_feedback_never_becomes_success(tmp_path, result):
    runner, _, _ = setup(tmp_path, results=(result,))
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.INFRA_ERROR
    assert record.grade is None


def test_resume_from_durable_boundary_preserves_budget_and_source(tmp_path):
    runner, _, backend = setup(tmp_path)
    with pytest.raises(EpisodePaused):
        runner.run_episode(task(), CONFIG, episode_id="resume-test", pause_after_steps=2)
    assert backend.files["solution.py"] == "value = 2\n"
    resumed, client, backend2 = setup(tmp_path)
    result = resumed.resume_episode("resume-test")
    assert result.ended_by == ErrorCode.SUBMITTED
    assert backend2.files == backend.files
    assert len(client.calls) == 2
    assert resumed.budget.main_steps == 4
    before = len(client.calls)
    assert resumed.resume_episode("resume-test") == result
    assert len(client.calls) == before


def test_ambiguous_crash_keeps_evidence_and_never_replays_call(tmp_path):
    runner, _, _ = setup(tmp_path)
    with pytest.raises(EpisodePaused):
        runner.run_episode(task(), CONFIG, episode_id="ambiguous", pause_after_steps=1)
    runner.events.append("ambiguous", "step_intent", main_step=1)
    resumed, client, _ = setup(tmp_path)
    result = resumed.resume_episode("ambiguous")
    assert result.ended_by == ErrorCode.INFRA_ERROR
    assert client.calls == []
    assert resumed.checkpoints.load("ambiguous-ambiguous")["event_count"] > 0


def test_resume_refuses_changed_runtime_and_corrupt_terminal_log(tmp_path):
    runner, _, _ = setup(tmp_path)
    with pytest.raises(EpisodePaused):
        runner.run_episode(task(), CONFIG, episode_id="config", pause_after_steps=1)
    resumed, _, _ = setup(tmp_path)
    resumed.runtime.context_chars += 10
    with pytest.raises(ValueError, match="configuration"):
        resumed.resume_episode("config")
    other, _, _ = setup(tmp_path / "other")
    result = other.run_episode(task(), CONFIG)
    other.events.append(result.episode_id, "unexpected")
    with pytest.raises(ValueError, match="terminal"):
        other.resume_episode(result.episode_id)


def test_multiple_episodes_do_not_share_sessions(tmp_path):
    one, _, _ = setup(tmp_path / "one")
    two, client, _ = setup(tmp_path / "two")
    result1 = one.run_episode(task(), CONFIG)
    result2 = two.run_episode(task(), CONFIG)
    assert result1.root_session_id != result2.root_session_id
    assert result1.episode_id not in str(client.calls)


def test_context_preserves_exact_logged_model_inputs(tmp_path):
    runner, client, _ = setup(tmp_path)
    result = runner.run_episode(task(), CONFIG)
    requests = [e for e in runner.events.read(result.episode_id) if e["kind"] == "model_request"]
    assert len(requests) == len(client.calls)
    for request, (_, messages, *_) in zip(requests, client.calls, strict=True):
        assert request["messages"] == [m.model_dump(mode="json") for m in messages]


def test_unbound_entrypoint_fails_explicitly():
    with pytest.raises(RuntimeError, match="bind"):
        run_episode(task(), CONFIG)


def test_fixed_coder_receives_planner_and_reviewer_content(tmp_path):
    runner, client, _ = setup(tmp_path, workflow="fixed", results=("SUCCESS", "SUCCESS"))
    runner.run_episode(task(), CONFIG)
    coders = [
        json.loads(messages[-1].content)
        for role, messages, *_ in client.calls
        if role == Role.CODER
    ]
    assert len(coders) == 2
    first_feedback = json.loads(coders[0]["instruction"]["feedback"])
    second_feedback = json.loads(coders[1]["instruction"]["feedback"])
    assert first_feedback[0]["data"]["role"] == "planner"
    assert first_feedback[0]["data"]["text"] == "Use public evidence."
    assert any(x["data"].get("role") == "reviewer" and x["data"]["text"] for x in second_feedback)


def test_terminal_resume_restores_submitted_snapshot_into_new_backend(tmp_path):
    original, _, _ = setup(tmp_path)
    record = original.run_episode(task(), CONFIG)
    resumed, client, backend = setup(tmp_path)
    assert backend.files["solution.py"] == "value = 0\n"
    assert resumed.resume_episode(record.episode_id) == record
    assert backend.files["solution.py"] == "value = 2\n"
    assert record.final_snapshot_id in backend.snapshots
    assert client.calls == []


def test_failed_real_call_records_unknown_cost_and_safe_provider_metadata(tmp_path):
    main = ScriptClient([RuntimeError("secret")])
    main.synthetic = False
    main.metadata_for = lambda _: {"request_id": "req-1", "attempt_count": 1}
    sub = ScriptClient([])
    backend = FixtureBackend({"solution.py": "value = 0\n"})
    runtime = Runtime(
        main, {r: sub for r in (Role.PLANNER, Role.CODER, Role.REVIEWER)}, backend, tmp_path
    )
    runner = EpisodeRunner(runtime)
    record = runner.run_episode(task(), CONFIG)
    assert record.cost_usd is None
    errors = [e for e in runner.events.read(record.episode_id) if e["kind"] == "model_error"]
    assert errors[0]["provider"]["request_id"] == "req-1"


def test_baseline_provenance_ignores_unused_main(tmp_path):
    main = ScriptClient([])
    sub = ScriptClient([])
    sub.synthetic = False
    backend = FixtureBackend({"solution.py": "value = 0\n"})
    backend.synthetic = False  # Unit-test the provenance selector, not real execution.
    runtime = Runtime(
        main,
        {r: sub for r in (Role.PLANNER, Role.CODER, Role.REVIEWER)},
        backend,
        tmp_path,
        workflow="fixed",
    )
    assert EpisodeRunner(runtime)._is_synthetic() is False


def test_main_sub_model_alias_is_rejected(tmp_path):
    main, sub = ScriptClient([]), ScriptClient([])
    main.synthetic = sub.synthetic = False
    main.model = sub.model = object()
    with pytest.raises(ValueError, match="independent"):
        Runtime(main, {Role.CODER: sub}, FixtureBackend({"solution.py": "value = 0\n"}), tmp_path)


def test_backend_invalid_patch_is_recoverable(tmp_path):
    runner, _, backend = setup(
        tmp_path,
        [
            act("apply_patch", path="solution.py", patch=patch(99, 2)),
            act("apply_patch", path="solution.py", patch=patch()),
            DIRECT[2],
            DIRECT[3],
        ],
    )
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert runner.observations[0].error_code == ErrorCode.INVALID_ACTION
    assert backend.files["solution.py"] == "value = 2\n"


def test_terminal_workspace_loss_keeps_episode_record(tmp_path):
    runner, _, backend = setup(tmp_path, [act("run_public_tests", test_suite_id="public")])
    original = backend.export_state

    def broken_suite(suite):
        from copatch_rl.harness.execution import BackendError

        backend.export_state = lambda: (_ for _ in ()).throw(
            BackendError(ErrorCode.INFRA_ERROR, "gone")
        )
        raise BackendError(ErrorCode.INFRA_ERROR, "workspace lost")

    backend.run_public_tests = broken_suite
    result = runner.run_episode(task(), CONFIG)
    assert result.ended_by == ErrorCode.INFRA_ERROR
    assert runner.events.read(result.episode_id)[-1]["kind"] == "checkpoint_unavailable"
    backend.export_state = original


def test_readonly_public_file_can_be_read_but_not_patched(tmp_path):
    runner, _, _ = setup(
        tmp_path,
        [
            act("read_file", path="interface.py"),
            act("apply_patch", path="interface.py", patch="bad"),
            DIRECT[3],
        ],
    )
    runner.runtime.backend = FixtureBackend(
        {"solution.py": "value = 0\n", "interface.py": "API = 1\n"}, allowed_files=("solution.py",)
    )
    runner.runtime.readable_files = ("solution.py", "interface.py")
    record = runner.run_episode(task(), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert runner.observations[0].data["content"] == "API = 1\n"
    assert runner.observations[1].error_code == ErrorCode.PERMISSION_DENIED


def test_executor_receives_remaining_episode_deadline(tmp_path):
    runner, _, backend = setup(tmp_path, [DIRECT[2], DIRECT[3]])
    original = backend.run_public_tests_limited
    seen = []

    def limited(suite, timeout):
        seen.append(timeout)
        return original(suite, timeout)

    backend.run_public_tests_limited = limited
    record = runner.run_episode(task(wall_time_seconds=10), CONFIG)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert len(seen) == 1 and 0 < seen[0] <= 10


def test_overbudget_response_still_records_actual_cost(tmp_path):
    runner, _, _ = setup(tmp_path, [DIRECT[3]], client=ScriptClient([DIRECT[3]], tokens=10))
    runner.runtime.prices = {Role.MAIN: (2.0, 4.0)}
    record = runner.run_episode(task(max_generated_tokens=5), CONFIG)
    assert record.ended_by == ErrorCode.BUDGET_EXHAUSTED
    assert record.cost_usd == pytest.approx((5 * 2 + 10 * 4) / 1e6)


@pytest.mark.parametrize("price", [float("nan"), float("inf"), -1.0])
def test_invalid_price_is_rejected_before_calls(tmp_path, price):
    runner, _, _ = setup(tmp_path)
    runner.runtime.prices = {Role.MAIN: (price, 0.0)}
    with pytest.raises(ValueError, match="pricing"):
        runner.runtime.__post_init__()


def test_incomplete_main_generation_cannot_export_partial_training_trajectory(tmp_path):
    from copatch_rl.models import ModelCallError

    client = ScriptClient(
        [act("read_file", path="solution.py"), ModelCallError(ErrorCode.TIMEOUT, "timeout")],
        sampling=True,
    )
    runner, _, backend = setup(tmp_path, client=client)
    client.synthetic = False
    backend.synthetic = False
    runner.runtime.sub_clients = {}
    record = runner.run_episode(task(), CONFIG, group_id="group-1")
    assert record.ended_by == ErrorCode.TIMEOUT
    assert len(runner.generations) == 1
    with pytest.raises(ValueError, match="incomplete Main"):
        runner.trajectory(record.episode_id)


def test_unknown_prior_retry_usage_stops_episode_with_unknown_cost(tmp_path):
    client = ScriptClient([DIRECT[3]])
    client.metadata_for = lambda _: {"attempt_count": 2, "usage_unknown": True}
    runner, _, _ = setup(tmp_path, client=client)
    runner.runtime.prices = {Role.MAIN: (1.0, 1.0)}
    result = runner.run_episode(task(), CONFIG)
    assert result.cost_usd is None
    assert result.ended_by == ErrorCode.MODEL_ERROR
    assert result.final_snapshot_id is None
    assert len(client.calls) == 1
