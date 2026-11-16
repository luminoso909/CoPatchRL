"""Opt-in C+B integration using a pre-existing development image only.

COPATCH_B_DOCKER_TESTS=1 COPATCH_B_DOCKER_IMAGE=<local immutable image ID>
No pull is performed. Models remain scripted; candidate execution and grading are real Docker.
"""

import json
import os

import pytest

from copatch_rl.contracts import (
    Action,
    Budget,
    ErrorCode,
    ModelResponse,
    Role,
    RunConfig,
    TaskSpec,
    TokenUsage,
)
from copatch_rl.harness.evaluation import convert_events
from copatch_rl.harness.execution import CExecutionBackend

pytestmark = pytest.mark.skipif(
    os.environ.get("COPATCH_B_DOCKER_TESTS") != "1", reason="real B+C Docker opt-in"
)

INITIAL = "def count_positive(values):\n    return sum(1 for value in values if value >= 0)\n"
PATCH = (
    "--- a/solution.py\n+++ b/solution.py\n@@ -1,2 +1,2 @@\n"
    " def count_positive(values):\n"
    "-    return sum(1 for value in values if value >= 0)\n"
    "+    return sum(1 for value in values if value > 0)\n"
)


def setup_c(tmp_path, *, resume=False):
    public = pytest.importorskip("copatch_rl.execution.public_tests")
    sandbox = pytest.importorskip("copatch_rl.execution.sandbox")
    grader = pytest.importorskip("copatch_rl.execution.grader")
    image = os.environ.get("COPATCH_B_DOCKER_IMAGE")
    if not image or not image.startswith("sha256:"):
        pytest.fail("Set COPATCH_B_DOCKER_IMAGE to an existing immutable local image ID")
    initial = tmp_path / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "solution.py").write_text(INITIAL)
    suite = public.PublicSuite(
        "public",
        "positive",
        "solution.py",
        "count_positive",
        (public.PublicCase("mixed", "[[-1, 0, 1]]", "1"),),
    )
    store = {}
    backend = CExecutionBackend.create(
        task_id="positive",
        workspace_id="positive-workspace",
        root=tmp_path / "runs",
        initial_root=initial,
        readable_files=("solution.py",),
        allowed_files=("solution.py",),
        suite_id="public",
        suites={"public": suite},
        image=image,
        snapshot_store=store,
        limits=sandbox.Limits(seconds=20),
        resume=resume,
    )
    private = grader.Grader(
        store,
        {
            "positive": grader.Task(
                "solution.py",
                "count_positive",
                (grader.Case("[[0]]", "0"), grader.Case("[[2, -1]]", "1")),
            )
        },
        image,
        sandbox.Limits(seconds=20),
    )
    return backend, private


def test_real_docker_function_feedback_patch_checkpoint_submit_and_private_grade(tmp_path):
    backend, grader = setup_c(tmp_path)
    failed = backend.run_public_tests("public")
    assert failed.status == "TEST_FAILED"
    assert failed.data["failed"] == 1
    backend.apply_patch("solution.py", PATCH, backend.code_hash())
    state = backend.export_state()
    backend.restore_state(state)
    passed = backend.run_public_tests("public")
    assert passed.status == "SUCCESS"
    assert passed.code_hash == backend.code_hash()
    backend.submit("final")
    assert grader.score("final", "positive").status == "SUCCESS"


def _response(action=None, text=""):
    return ModelResponse(
        requested_model="script",
        returned_model="script",
        model_revision="fixture-v1",
        text=text,
        action=action,
        stop_reason="synthetic",
        usage=TokenUsage(input_tokens=1, output_tokens=1),
        elapsed_ms=0,
    )


@pytest.mark.parametrize("resume", [False, True])
def test_runtime_c_real_docker_dynamic_delegation_and_independent_grading(tmp_path, resume):
    workflow = pytest.importorskip("copatch_rl.harness.workflow")
    fake = pytest.importorskip("copatch_rl.models.fake")
    backend, grader = setup_c(tmp_path)
    # This observed failure is real container feedback, independent of the scripted models.
    assert backend.run_public_tests("public").status == "TEST_FAILED"
    actions = [
        ("call_planner", {"goal": "Repair count_positive"}),
        ("call_coder", {"instruction": "Fix zero boundary", "files": ["solution.py"]}),
        ("apply_patch", {"path": "solution.py", "patch": PATCH}),
        ("run_public_tests", {"test_suite_id": "public"}),
        ("submit", {"reason": "Public feedback checked"}),
    ]
    main = fake.FakeClient(
        {
            Role.MAIN: [
                _response(Action(tool_name=tool, arguments=args, main_step=i))
                for i, (tool, args) in enumerate(actions)
            ]
        }
    )
    subs = {
        Role.PLANNER: fake.FakeClient({Role.PLANNER: [_response(text="Exclude zero.")]}),
        Role.CODER: fake.FakeClient(
            {Role.CODER: [_response(text=json.dumps({"path": "solution.py", "patch": PATCH}))]}
        ),
        Role.REVIEWER: fake.FakeClient({Role.REVIEWER: []}),
    }
    runtime = workflow.Runtime(main, subs, backend, tmp_path / "artifacts")
    task = TaskSpec(
        task_id="positive",
        description="Count strictly positive values",
        entrypoint="count_positive",
        allowed_files=("solution.py",),
        public_suite_id="public",
        budget=Budget(
            max_main_steps=10,
            max_sub_calls=3,
            max_public_tests=2,
            max_code_revisions=2,
            max_generated_tokens=100,
            wall_time_seconds=120,
        ),
        split="smoke",
        task_family="fixture-positive",
        difficulty="easy",
        kind="function",
        source_revision="handwritten-v1",
        initial_snapshot="host-only-initial",
        private_suite_id="private-hidden-positive",
    )
    runner = workflow.EpisodeRunner(runtime)
    config = RunConfig(mode="local", policy_version="fixture-v1", seed=0)
    all_clients = [main, *subs.values()]
    if resume:
        with pytest.raises(workflow.EpisodePaused):
            runner.run_episode(task, config, episode_id="resume-case", pause_after_steps=3)
        resumed_backend, grader = setup_c(tmp_path, resume=True)
        resumed_main = fake.FakeClient(
            {
                Role.MAIN: [
                    _response(Action(tool_name=tool, arguments=args, main_step=i))
                    for i, (tool, args) in enumerate(actions)
                    if i >= 3
                ]
            }
        )
        resumed_subs = {role: fake.FakeClient({role: []}) for role in subs}
        resumed_runtime = workflow.Runtime(
            resumed_main, resumed_subs, resumed_backend, tmp_path / "artifacts"
        )
        runner = workflow.EpisodeRunner(resumed_runtime)
        record = runner.resume_episode("resume-case")
        backend = resumed_backend
        all_clients.extend([resumed_main, *resumed_subs.values()])
    else:
        record = runner.run_episode(task, config)
    assert record.ended_by == ErrorCode.SUBMITTED
    assert record.grade is None
    assert grader.score(record.final_snapshot_id, task.task_id).status == "SUCCESS"
    events = runner.events.read(record.episode_id)
    test_events = [
        e for e in events if e["kind"] == "observation" and e["observation"]["data"].get("passed")
    ]
    assert len(test_events) == 1
    assert test_events[0]["observation"]["data"]["passed"] == 1
    assert all(e["synthetic"] for e in events if e["kind"] in {"action", "observation"})
    trajectories = pytest.importorskip("copatch_rl.data.trajectories")
    projected = convert_events(events)
    # Independent test oracle: this scenario mutates source only at step 2's patch.
    expected_hashes = {
        (row["episode_id"], row["sequence"]): (
            backend.initial_hash
            if original["main_step"] < 2 or (original["main_step"] == 2 and row["kind"] == "action")
            else backend.code_hash()
        )
        for row in projected
        for original in events
        if original["event_id"] == row["event_id"]
    }
    validation = trajectories.validate(projected, expected_hashes, mode="sft")
    assert validation.valid, validation.errors
    assert validation.synthetic
    requests = [request for client in all_clients for request in client.requests]
    assert "private-hidden-positive" not in repr(requests)
    assert "host-only-initial" not in repr(requests)


def test_real_docker_public_deadline_cancels_slow_candidate(tmp_path):
    from time import monotonic

    backend, _ = setup_c(tmp_path)
    sleeping_patch = (
        "--- a/solution.py\n+++ b/solution.py\n@@ -1,2 +1,3 @@\n"
        " def count_positive(values):\n"
        "+    __import__('time').sleep(10)\n"
        "     return sum(1 for value in values if value >= 0)\n"
    )
    backend.apply_patch("solution.py", sleeping_patch, backend.code_hash())
    expected_hash = backend.code_hash()
    started = monotonic()
    feedback = backend.run_public_tests_limited("public", 1.0)
    elapsed = monotonic() - started
    assert feedback.status == "TIMEOUT"
    assert feedback.code_hash == expected_hash
    assert elapsed < 8, "deadline must cancel the ten-second candidate, not just relabel completion"
