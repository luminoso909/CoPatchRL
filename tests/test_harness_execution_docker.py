"""Opt-in C+B integration using a pre-existing development image only.

COPATCH_B_DOCKER_TESTS=1 COPATCH_B_DOCKER_IMAGE=<local immutable image ID>
No pull is performed. Most tests use scripted models; the GRPO test samples a tiny random model.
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


def test_a_grpo_uses_b_sampling_and_c_independent_function_grade(tmp_path):
    """Exercise the three PRs with a tiny random model and a hand-written Python task."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from copatch_rl.harness.workflow import EpisodeRunner, Runtime
    from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient

    training = pytest.importorskip("copatch_rl.training.grpo_adapter")
    training_config = pytest.importorskip("copatch_rl.training.config")
    model_setup = pytest.importorskip("copatch_rl.training.model_setup")
    rollout = pytest.importorskip("copatch_rl.training.rollout")
    grader_module = pytest.importorskip("copatch_rl.execution.grader")
    public = pytest.importorskip("copatch_rl.execution.public_tests")
    sandbox = pytest.importorskip("copatch_rl.execution.sandbox")

    class FixtureTokenizer:
        """Render fixed public contexts and map sampled tokens to allowed fixture actions."""

        eos_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            self.patched = any("Patch applied" in message["content"] for message in messages)
            return "after-patch" if self.patched else "initial"

        def __call__(self, rendered, **kwargs):
            ids = [2, 3] if rendered == "after-patch" else [1, 2]
            return {"input_ids": torch.tensor([ids])}

        def decode(self, generated, **kwargs):
            if not self.patched and generated[0] % 2 == 0:
                return json.dumps(
                    {
                        "tool_name": "apply_patch",
                        "arguments": {"path": "solution.py", "patch": PATCH},
                    }
                )
            return json.dumps({"tool_name": "submit", "arguments": {"reason": "fixture"}})

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        base = transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config(
                vocab_size=8,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
        )
        model = model_setup.attach_main_lora(base, target_modules=("q_proj", "v_proj"), rank=2)

    image = os.environ.get("COPATCH_B_DOCKER_IMAGE")
    if not image or not image.startswith("sha256:"):
        pytest.fail("Set COPATCH_B_DOCKER_IMAGE to an existing immutable local image ID")
    client = LocalModelClient(
        LocalConfig(
            model_id="tiny-random",
            revision="fixture-17",
            role_group="main",
            do_sample=True,
            max_new_tokens=1,
        ),
        model=model,
        tokenizer=FixtureTokenizer(),
    )
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "solution.py").write_text(INITIAL)
    suite = public.PublicSuite(
        "public",
        "positive",
        "solution.py",
        "count_positive",
        (public.PublicCase("mixed", "[[-1, 0, 1]]", "1"),),
    )
    store = {}
    grader = grader_module.Grader(
        store,
        {
            "positive": grader_module.Task(
                "solution.py", "count_positive", (grader_module.Case("[[0, 1]]", "1"),)
            )
        },
        image,
        sandbox.Limits(seconds=20),
    )
    source_hashes = {}
    runners = {}

    def make_runner(task, _config, episode_id):
        backend = CExecutionBackend.create(
            task_id=task.task_id,
            workspace_id=episode_id,
            root=tmp_path / "runs",
            initial_root=initial,
            readable_files=task.allowed_files,
            allowed_files=task.allowed_files,
            suite_id=task.public_suite_id,
            suites={"public": suite},
            image=image,
            snapshot_store=store,
            limits=sandbox.Limits(seconds=20),
        )
        source_hashes[episode_id] = backend.initial_hash
        runner = EpisodeRunner(Runtime(client, {}, backend, tmp_path / "artifacts"))
        runners[episode_id] = runner
        return runner

    task = TaskSpec(
        task_id="positive",
        description="Count strictly positive values",
        entrypoint="count_positive",
        allowed_files=("solution.py",),
        public_suite_id="public",
        budget=Budget(
            max_main_steps=3,
            max_sub_calls=0,
            max_public_tests=0,
            max_code_revisions=1,
            max_generated_tokens=10,
            wall_time_seconds=120,
        ),
        split="train",
        task_family="fixture-positive",
        difficulty="easy",
        kind="function",
        source_revision="handwritten-v1",
        initial_snapshot="host-only-initial",
        private_suite_id="fixture-hidden-positive",
    )
    optimizer = torch.optim.AdamW(model_setup.trainable_main_parameters(model), lr=0.01)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    result = training.sample_and_update(
        model,
        optimizer,
        rollout.TrainingAdapter(make_runner, grader.score),
        task,
        RunConfig(mode="local", policy_version="old-fixture", seed=7),
        settings=training_config.GRPOSettings(completion_budget=4),
        group_id="integration-docker",
    )

    assert result.group.complete and len(result.group.attempts) == 4
    assert len(source_hashes) == 4 and len(set(source_hashes.values())) == 1
    assert {row.episode.reward for row in result.group.trajectories} == {0.0, 1.0}
    assert result.loss is not None
    for trajectory in result.group.trajectories:
        record = trajectory.episode
        assert record.final_snapshot_id in store and record.grade is not None
        assert record.grade.submitted_snapshot_id == record.final_snapshot_id
        source = runners[record.episode_id].trajectory(record.episode_id)
        assert source.episode.grade is None and source.episode.reward is None
        assert source.main_generations == trajectory.main_generations
    assert any(
        not torch.equal(param, before[name])
        for name, param in model.named_parameters()
        if param.requires_grad
    )
    assert all(
        torch.equal(param, before[name])
        for name, param in model.named_parameters()
        if not param.requires_grad
    )
