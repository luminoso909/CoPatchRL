"""Run against C's actual package in the C+B integration worktree, not replacement classes."""

from dataclasses import replace

import pytest

from copatch_rl.contracts import ErrorCode
from copatch_rl.harness.execution import BackendError, CExecutionBackend

workspace_module = pytest.importorskip("copatch_rl.execution.workspace")
public_module = pytest.importorskip("copatch_rl.execution.public_tests")
sandbox_module = pytest.importorskip("copatch_rl.execution.sandbox")
grader_module = pytest.importorskip("copatch_rl.execution.grader")

INITIAL = "def f():\n    return 0\n"
PATCH = (
    "--- a/solution.py\n+++ b/solution.py\n@@ -1,2 +1,2 @@\n"
    " def f():\n-    return 0\n+    return 1\n"
)


def make_backend(tmp_path, *, workspace_id="w", store=None, resume=False):
    initial = tmp_path / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "solution.py").write_text(INITIAL)
    (initial / "read_only.py").write_text("READ_ONLY = True\n")
    calls = []

    def runner(snapshot, entrypoint, image, limits):
        # Mock only the process boundary; C compares the returned value and counts.
        calls.append(snapshot)
        value = b"1" if b"return 1" in dict(snapshot.files)["solution.py"] else b"0"
        return sandbox_module.ExecutionResult(
            "EXITED", 0, value, False, snapshot.code_hash, image, "fixture-platform"
        )

    suite = public_module.PublicSuite(
        "public", "task", "solution.py", "f", (public_module.PublicCase("one", "[]", "1"),)
    )
    backend = CExecutionBackend.create(
        task_id="task",
        workspace_id=workspace_id,
        root=tmp_path / "runs",
        initial_root=initial,
        readable_files=("solution.py", "read_only.py"),
        allowed_files=("solution.py",),
        new_files=("added.py",),
        suite_id="public",
        suites={"public": suite},
        image="fixture-image",
        snapshot_store=store,
        runner=runner,
        synthetic=True,
        resume=resume,
    )
    return backend, calls, runner


def test_real_c_workspace_executor_submit_and_grader(tmp_path):
    store = {}
    backend, calls, runner = make_backend(tmp_path, store=store)
    initial = backend.initial_hash
    first = backend.run_public_tests("public")
    assert first.status == "TEST_FAILED"
    assert first.code_hash == initial
    assert first.data["failed"] == 1
    new_hash = backend.apply_patch("solution.py", PATCH, initial)
    assert new_hash != initial
    assert backend.run_public_tests("public").status == "SUCCESS"
    assert len(calls) == 2
    assert backend.submit("s1") == "s1"
    assert isinstance(store["s1"], grader_module.Frozen)
    assert store["s1"].snapshot.code_hash == new_hash
    grader = grader_module.Grader(
        store,
        {"task": grader_module.Task("solution.py", "f", (grader_module.Case("[]", "1"),))},
        "fixture-image",
        runner=runner,
    )
    assert grader.score("s1", "task").status == "SUCCESS"
    with pytest.raises(BackendError) as error:
        backend.apply_patch("solution.py", PATCH, new_hash)
    assert error.value.code == ErrorCode.PERMISSION_DENIED


def test_c_checkpoint_restores_fresh_directory_and_rebinds_executor(tmp_path):
    store = {}
    backend, _, _ = make_backend(tmp_path, store=store)
    backend.apply_patch("solution.py", PATCH, backend.code_hash())
    create = "--- /dev/null\n+++ b/added.py\n@@ -0,0 +1 @@\n+new\n"
    backend.apply_patch("added.py", create, backend.code_hash())
    state = backend.export_state()
    old_workspace = backend._workspace
    backend.restore_state(state)
    assert backend._workspace is not old_workspace
    assert backend.read_file("added.py") == "new\n"
    assert backend.run_public_tests("public").status == "SUCCESS"
    backend.submit("done")
    submitted = backend.export_state()
    backend.restore_state(submitted)
    assert backend.code_hash() == submitted["code_hash"]
    assert "done" in store
    with pytest.raises(BackendError):
        backend.submit("other")


def test_c_permissions_hash_mismatch_and_null_feedback(tmp_path):
    backend, _, _ = make_backend(tmp_path)
    with pytest.raises(BackendError) as error:
        backend.apply_patch("read_only.py", PATCH, backend.code_hash())
    assert error.value.code == ErrorCode.PERMISSION_DENIED
    with pytest.raises(BackendError) as error:
        backend.apply_patch("solution.py", PATCH, "stale")
    assert error.value.code == ErrorCode.INVALID_ACTION
    assert backend.run_public_tests("wrong").status == "PERMISSION_DENIED"
    backend._executor = public_module.Executor({}, {}, "fixture-image")
    result = backend.run_public_tests("public")
    assert result.status == "PERMISSION_DENIED"
    assert result.code_hash is None


def test_c_restore_rejects_changed_initial_asset_and_keeps_live_workspace(tmp_path):
    backend, _, _ = make_backend(tmp_path)
    state = backend.export_state()
    (tmp_path / "initial" / "solution.py").write_text("changed")
    with pytest.raises(BackendError) as error:
        backend.restore_state(state)
    assert error.value.code == ErrorCode.INFRA_ERROR
    assert backend.read_file("solution.py") == INITIAL


def test_c_rejects_snapshot_collision_without_freezing_workspace(tmp_path):
    store = {}
    backend, _, _ = make_backend(tmp_path, store=store)
    snapshot = backend._workspace.snapshot("collision")
    store["collision"] = grader_module.Frozen(
        "other", replace(snapshot, code_hash="other"), "other"
    )
    with pytest.raises(BackendError):
        backend.submit("collision")
    backend.apply_patch("solution.py", PATCH, backend.code_hash())
    assert backend.submit("available") == "available"


def test_c_symlink_change_never_returns_host_content(tmp_path):
    backend, _, _ = make_backend(tmp_path)
    external = tmp_path / "private.txt"
    external.write_text("private content")
    target = tmp_path / "runs" / "w" / "project" / "solution.py"
    target.unlink()
    target.symlink_to(external)
    with pytest.raises(BackendError) as error:
        backend.read_file("solution.py")
    assert "private content" not in str(error.value)
    with pytest.raises(BackendError):
        backend.code_hash()


def test_c_new_process_resume_reuses_logical_id_and_restores_checkpoint(tmp_path):
    first, _, _ = make_backend(tmp_path)
    first.apply_patch("solution.py", PATCH, first.code_hash())
    state = first.export_state()
    second, _, _ = make_backend(tmp_path, resume=True)
    second.restore_state(state)
    assert second.workspace_id == first.workspace_id
    assert second.code_hash() == first.code_hash()
    assert second.run_public_tests("public").status == "SUCCESS"


def test_c_public_deadline_is_shared_across_cases_without_mutating_executor(tmp_path, monkeypatch):
    import copatch_rl.harness.execution as bridge

    backend, _, _ = make_backend(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(bridge, "monotonic", lambda: clock[0])
    calls = []

    def runner(snapshot, entrypoint, image, limits, *, cancel=None):
        calls.append((limits.seconds, cancel))
        clock[0] += 2
        return sandbox_module.ExecutionResult(
            "EXITED", 0, b"1", False, snapshot.code_hash, image, "fixture-platform"
        )

    suite = public_module.PublicSuite(
        "public",
        "task",
        "solution.py",
        "f",
        tuple(public_module.PublicCase(str(i), "[]", "1") for i in range(3)),
    )
    executor = public_module.Executor(
        {"w": public_module.Binding("task", "public", backend._workspace)},
        {"public": suite},
        "fixture-image",
        sandbox_module.Limits(seconds=20),
        runner=runner,
    )
    backend._executor = executor
    result = backend.run_public_tests_limited("public", 3.0)
    assert result.status == "TIMEOUT"
    assert result.code_hash == backend.code_hash()
    assert [seconds for seconds, _ in calls] == [3.0, 1.0]
    assert all(cancel is not None for _, cancel in calls)
    assert result.data["passed"] == 1
    assert executor._runner is runner
    assert executor._limits.seconds == 20
    assert backend._executor is executor


def test_c_zero_deadline_does_not_invoke_runner(tmp_path):
    backend, calls, _ = make_backend(tmp_path)
    feedback = backend.run_public_tests_limited("public", 0)
    assert feedback.status == "TIMEOUT"
    assert calls == []
    assert feedback.code_hash == backend.code_hash()


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan"), True])
def test_c_invalid_deadline_rejected(tmp_path, timeout):
    backend, _, _ = make_backend(tmp_path)
    with pytest.raises(ValueError):
        backend.run_public_tests_limited("public", timeout)


def test_c_absent_new_target_is_empty_but_missing_original_is_error(tmp_path):
    backend, _, _ = make_backend(tmp_path)
    initial_hash = backend.code_hash()
    assert backend.read_file("added.py") == ""
    assert backend.code_hash() == initial_hash
    create = "--- /dev/null\n+++ b/added.py\n@@ -0,0 +1 @@\n+created\n"
    backend.apply_patch("added.py", create, backend.code_hash())
    assert backend.read_file("added.py") == "created\n"
    backend.restore_state(backend.export_state())
    assert backend.read_file("added.py") == "created\n"
    remove = "--- a/solution.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-def f():\n-    return 0\n"
    backend.apply_patch("solution.py", remove, backend.code_hash())
    with pytest.raises(BackendError) as error:
        backend.read_file("solution.py")
    assert error.value.code == ErrorCode.TOOL_ERROR
    with pytest.raises(BackendError) as error:
        backend.read_file("unknown.py")
    assert error.value.code == ErrorCode.PERMISSION_DENIED


def test_c_new_target_symlink_is_not_treated_as_empty(tmp_path):
    backend, _, _ = make_backend(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    target = tmp_path / "runs" / "w" / "project" / "added.py"
    target.symlink_to(secret)
    with pytest.raises(BackendError) as error:
        backend.read_file("added.py")
    assert error.value.code == ErrorCode.PERMISSION_DENIED


def test_repository_runtime_public_view_readonly_patch_resume_and_diagnostic_feedback(tmp_path):
    import json

    from copatch_rl.contracts import (
        Action,
        Budget,
        ModelResponse,
        Role,
        RunConfig,
        TaskSpec,
        TokenUsage,
    )

    workflow = pytest.importorskip("copatch_rl.harness.workflow")
    fake = pytest.importorskip("copatch_rl.models.fake")
    repository = pytest.importorskip("copatch_rl.execution.repository_tests")
    initial = tmp_path / "repo-initial"
    initial.mkdir()
    (initial / "module.py").write_text("def answer():\n    return 1\n")
    (initial / "helper.py").write_text("PUBLIC_EXPECTED = 2\n")
    (initial / "private_score.py").write_text("HOST_PRIVATE_MARKER = 'secret'\n")
    tests = (
        (
            "public_tests/test_module.py",
            b"from module import answer\ndef test_answer(): assert answer() == 2\n",
        ),
    )
    node = "public_tests/test_module.py::test_answer"
    image = "sha256:" + "1" * 64
    suite = repository.RepositorySuite(
        "repo-public", "repo-task", tests, workspace_module._hash(tests), (node,), image
    )
    process_inputs = []

    def process(snapshot, entrypoint, image_id, limits):
        process_inputs.append(dict(snapshot.files))
        assert b"return 2" in dict(snapshot.files)["module.py"]
        payload = {
            "collected": [node],
            "collection_errors": 0,
            "exit_code": 0,
            "reports": [[node, phase, "passed", False] for phase in ("setup", "call", "teardown")],
        }
        return sandbox_module.ExecutionResult(
            "EXITED",
            0,
            json.dumps(payload).encode(),
            False,
            snapshot.code_hash,
            image_id,
            "fixture",
        )

    def build_backend(*, resume=False):
        return CExecutionBackend.create(
            task_id="repo-task",
            workspace_id="repo-workspace",
            root=tmp_path / "repo-runs",
            initial_root=initial,
            readable_files=("module.py", "helper.py"),
            allowed_files=("module.py",),
            suite_id="repo-public",
            suites={"repo-public": suite},
            image=image,
            runner=process,
            synthetic=True,
            resume=resume,
        )

    patch = (
        "--- a/module.py\n+++ b/module.py\n@@ -1,2 +1,2 @@\n"
        " def answer():\n-    return 1\n+    return 2\n"
    )
    actions = [
        ("read_file", {"path": "helper.py"}),
        ("apply_patch", {"path": "helper.py", "patch": patch}),
        ("call_coder", {"instruction": "Use public helper value 2", "files": ["module.py"]}),
        ("apply_patch", {"path": "module.py", "patch": patch}),
        ("run_public_tests", {"test_suite_id": "repo-public"}),
        ("submit", {"reason": "Must not execute after diagnostic INFRA_ERROR"}),
    ]

    def response(*, action=None, text=""):
        return ModelResponse(
            requested_model="repo-script",
            returned_model="repo-script",
            model_revision="fixture-v1",
            action=action,
            text=text,
            stop_reason="synthetic",
            elapsed_ms=0,
            usage=TokenUsage(input_tokens=1, output_tokens=1),
        )

    def clients(start=0):
        main = fake.FakeClient(
            {
                Role.MAIN: [
                    response(action=Action(tool_name=tool, arguments=args, main_step=i))
                    for i, (tool, args) in enumerate(actions)
                    if i >= start
                ]
            }
        )
        sub = fake.FakeClient(
            {Role.CODER: [response(text=json.dumps({"path": "module.py", "patch": patch}))]}
        )
        return main, {role: sub for role in (Role.PLANNER, Role.CODER, Role.REVIEWER)}

    task = TaskSpec(
        task_id="repo-task",
        description="Repair answer using the public helper module",
        entrypoint="module.py",
        allowed_files=("module.py",),
        public_suite_id="repo-public",
        budget=Budget(
            max_main_steps=8,
            max_sub_calls=2,
            max_public_tests=1,
            max_code_revisions=2,
            max_generated_tokens=100,
            wall_time_seconds=60,
        ),
        split="smoke",
        task_family="repository-fixture",
        difficulty="small",
        kind="repo",
        source_revision="handwritten-repo-v1",
        initial_snapshot="/host/private-origin",
        private_suite_id="private-repository-score",
    )
    main, subs = clients()
    backend = build_backend()
    runtime = workflow.Runtime(
        main, subs, backend, tmp_path / "repo-artifacts", readable_files=("module.py", "helper.py")
    )
    first_runner = workflow.EpisodeRunner(runtime)
    with pytest.raises(workflow.EpisodePaused):
        first_runner.run_episode(
            task,
            RunConfig(mode="local", policy_version="fixture-policy", seed=7),
            episode_id="repo-episode",
            pause_after_steps=4,
        )
    before_resume_hash = backend.code_hash()
    resumed_backend = build_backend(resume=True)
    resumed_main, resumed_subs = clients(start=4)
    resumed = workflow.EpisodeRunner(
        workflow.Runtime(
            resumed_main,
            resumed_subs,
            resumed_backend,
            tmp_path / "repo-artifacts",
            readable_files=("module.py", "helper.py"),
        )
    )
    record = resumed.resume_episode("repo-episode")
    assert resumed_backend.code_hash() == before_resume_hash
    assert resumed_backend.read_file("helper.py") == "PUBLIC_EXPECTED = 2\n"
    assert resumed_backend.read_file("module.py") == "def answer():\n    return 2\n"
    assert record.ended_by == ErrorCode.INFRA_ERROR
    assert record.final_snapshot_id is None
    assert record.grade is None
    assert len(resumed_main.requests) == 1
    observations = [
        e["observation"] for e in resumed.events.read("repo-episode") if e["kind"] == "observation"
    ]
    assert observations[0]["data"]["content"] == "PUBLIC_EXPECTED = 2\n"
    assert observations[1]["error_code"] == "PERMISSION_DENIED"
    assert observations[-1]["status"] == "error"
    assert observations[-1]["error_code"] == "INFRA_ERROR"
    assert observations[-1]["data"]["diagnostic_only"] is True
    assert observations[-1]["data"]["passed"] == 1
    assert observations[-1]["code_hash"] == before_resume_hash
    assert process_inputs and "private_score.py" not in process_inputs[0]
    requests = repr([*main.requests, *subs[Role.CODER].requests, *resumed_main.requests])
    assert "PUBLIC_EXPECTED" in requests
    for hidden in ("/host/private-origin", "private-repository-score", "HOST_PRIVATE_MARKER"):
        assert hidden not in requests
