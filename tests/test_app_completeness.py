"""Application boundary tests; cross-owner paths run in the assembled Stage 1 tree."""

import json
import os
import sys
import types
from pathlib import Path

import pytest

from copatch_rl.app.cli import main
from copatch_rl.app.config import load_run, task_asset_path
from copatch_rl.app.demo import INITIAL, DemoClient, build_demo
from copatch_rl.models.local_qwen import LocalConfig, LocalModelClient, local_asset_hash


def inputs(tmp_path: Path, *, workflow: str = "dynamic") -> tuple[Path, Path, Path]:
    _, task, _ = build_demo(tmp_path / "template", "template")
    task = task.model_copy(update={"split": "train"})
    task_path = tmp_path / "task.json"
    task_path.write_text(task.model_dump_json())
    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "solution.py").write_text(INITIAL)
    public = {
        "suite_id": task.public_suite_id,
        "task_id": task.task_id,
        "source_path": "solution.py",
        "function": "count_positive",
        "cases": [{"case_id": "public", "args_json": "[[1]]", "expected_json": "1"}],
    }
    (tmp_path / "public_suite.json").write_text(json.dumps(public))
    private = {
        "schema_version": 1,
        "task_id": task.task_id,
        "source_path": "solution.py",
        "function": "count_positive",
        "cases": [{"args_json": "[[0.1]]", "expected_json": "1"}],
    }
    grader = tmp_path / "private.json"
    grader.write_text(json.dumps(private))
    for name in ("main", "sub", "adapter"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "weights.fixture").write_text("hand-written asset fingerprint fixture")
        (directory / "tokenizer.json").write_text("{}")
    runtime = tmp_path / "runtime.toml"
    runtime.write_text(
        '[run]\nmode="local"\npolicy_version="fixture-v1"\nseed=42\n'
        f'workflow="{workflow}"\n'
        '[main]\nmodel_id="main-fixture"\nrevision="fixture-revision"\n'
        'model_path="main"\ndevice="cpu"\ndtype="float32"\n'
        '[sub]\nmodel_id="sub-fixture"\nrevision="fixture-revision"\nmodel_path="sub"\n'
        '[execution]\nroot="workspaces"\ninitial_root="{task_dir}/snapshot"\n'
        'public_suite="{task_dir}/public_suite.json"\n'
        f'image="sha256:{"a" * 64}"\n'
    )
    return task_path, runtime, grader


@pytest.mark.parametrize("command", ["train", "evaluate"])
def test_cli_invokes_owner_entry_and_redacts_owner_error(tmp_path, monkeypatch, capsys, command):
    module_name = (
        "copatch_rl.training.runner" if command == "train" else "copatch_rl.evaluation.command"
    )
    module = types.ModuleType(module_name)
    calls = []

    def execute(path, **kwargs):
        calls.append((path, kwargs))
        return {"completed": True}

    setattr(module, "run_training" if command == "train" else "run_evaluation", execute)
    monkeypatch.setitem(sys.modules, module_name, module)
    arguments = [command, "--config", str(tmp_path / "run.toml")]
    if command == "train":
        arguments += ["--stage", "grpo", "--resume"]
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out) == {"completed": True}
    assert calls == [
        (tmp_path / "run.toml", {"stage": "grpo", "resume": True} if command == "train" else {})
    ]

    def fail(*args, **kwargs):
        raise ValueError("private expected result and secret must not be printed")

    setattr(module, "run_training" if command == "train" else "run_evaluation", fail)
    assert main(arguments) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == {"error": "ValueError"}


def test_named_inspect_id_and_ambiguous_identifiers(tmp_path, capsys):
    assert main(["demo", "--artifacts", str(tmp_path), "--run-id", "run"]) == 0
    capsys.readouterr()
    assert main(["inspect", "--episode-id", "run", "--artifacts", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["record"]["episode_id"] == "run"
    assert main(["inspect", "run", "--episode-id", "another"]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "ValueError"}


def test_local_content_identity_changes_when_same_path_is_replaced(tmp_path):
    (tmp_path / "weights.fixture").write_bytes(b"first")
    settings = LocalConfig("fixture", "fixed-revision", model_path=tmp_path)
    first = LocalModelClient(settings).identity
    (tmp_path / "weights.fixture").write_bytes(b"second")
    second = LocalModelClient(settings).identity
    assert first != second
    assert second["model_sha256"] == local_asset_hash(tmp_path)


def test_local_content_identity_rejects_linked_assets(tmp_path):
    source = tmp_path / "source"
    source.write_text("fixture")
    directory = tmp_path / "model"
    directory.mkdir()
    try:
        (directory / "weights").symlink_to(source)
    except OSError:
        pytest.skip("creating symlinks is unavailable on this host")
    with pytest.raises(ValueError, match="regular"):
        local_asset_hash(directory)


def test_task_asset_placeholder_is_explicit_and_does_not_evaluate(tmp_path):
    task = tmp_path / "task" / "task.json"
    assert task_asset_path("{task_dir}/snapshot", tmp_path, task) == task.parent / "snapshot"
    with pytest.raises(ValueError, match="only"):
        task_asset_path("{unknown}/secret", tmp_path, task)


@pytest.mark.parametrize("workflow", ["single", "fixed"])
def test_baselines_do_not_require_main_configuration(tmp_path, workflow):
    pytest.importorskip("copatch_rl.execution.fixtures")
    task, runtime, _ = inputs(tmp_path, workflow=workflow)
    text = runtime.read_text()
    runtime.write_text(text[: text.index("[main]")] + text[text.index("[sub]") :])
    built, _, _ = load_run(task, runtime, "without-main")
    assert built.workflow == workflow
    assert built.main_client is built.sub_clients[next(iter(built.sub_clients))]


def test_training_bridge_isolates_runtimes_and_rejects_input_drift(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("copatch_rl.training.rollout")
    pytest.importorskip("copatch_rl.execution.grader")
    from copatch_rl.app.training import build_training_task

    task_path, runtime_path, grader_path = inputs(tmp_path)
    model = torch.nn.Linear(2, 2)
    cache = {}
    adapter, task, config = build_training_task(
        task_path,
        runtime_path,
        grader_path,
        model=model,
        tokenizer=object(),
        artifacts=tmp_path / "runs",
        temperature=0.8,
        top_p=1.0,
        client_cache=cache,
    )
    again, _, _ = build_training_task(
        task_path,
        runtime_path,
        grader_path,
        model=model,
        tokenizer=object(),
        artifacts=tmp_path / "runs",
        temperature=0.8,
        top_p=1.0,
        client_cache=cache,
    )
    changed_policy = config.model_copy(update={"policy_version": "updated-policy"})
    first = adapter._make_runner(task, changed_policy, "first")
    second = adapter._make_runner(task, changed_policy, "second")
    assert first.runtime is not second.runtime
    assert first.runtime.backend is not second.runtime.backend
    assert first.runtime.main_client is second.runtime.main_client
    assert first.runtime.main_client.model is model
    assert first.runtime.main_client.settings.temperature == 0.8
    assert first.runtime.main_client.settings.do_sample
    assert first.runtime.sub_clients == second.runtime.sub_clients
    assert len(cache) == 1
    third = again._make_runner(task, changed_policy, "other-task-binding")
    assert third.runtime.sub_clients == first.runtime.sub_clients
    grader_path.write_text(grader_path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        adapter._make_runner(task, changed_policy, "third")


@pytest.mark.skipif(
    os.environ.get("COPATCH_B_DOCKER_TESTS") != "1", reason="configured training Docker opt-in"
)
def test_training_builder_samples_four_random_model_episodes_in_docker(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    setup = pytest.importorskip("copatch_rl.training.model_setup")
    pytest.importorskip("copatch_rl.execution.grader")
    from copatch_rl.app import training
    from copatch_rl.app.config import local_settings

    class Tokenizer:
        eos_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            return "fixture"

        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, ids, **kwargs):
            return json.dumps({"tool_name": "submit", "arguments": {"reason": "fixture"}})

    tiny = transformers.Qwen3Config(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = setup.attach_main_lora(
            transformers.Qwen3ForCausalLM(tiny), target_modules=("q_proj", "v_proj"), rank=2
        )
        sub_model = transformers.Qwen3ForCausalLM(tiny)
    task_path, runtime, grader = inputs(tmp_path)
    image = os.environ.get("COPATCH_B_DOCKER_IMAGE")
    assert image and image.startswith("sha256:")
    runtime.write_text(
        runtime.read_text()
        .replace("sha256:" + "a" * 64, image)
        .replace("[main]\n", "[main]\nmax_new_tokens=1\n")
    )
    frozen = []

    def local(values, base, role):
        client = LocalModelClient(
            local_settings(values, base, role), model=sub_model, tokenizer=Tokenizer()
        )
        frozen.append(client)
        return client

    monkeypatch.setattr(training, "_local", local)
    adapter, task, config = training.build_training_task(
        task_path,
        runtime,
        grader,
        model=model,
        tokenizer=Tokenizer(),
        artifacts=tmp_path / "rollouts",
        temperature=1.0,
        top_p=1.0,
    )
    group = adapter.sample_group(task, config, group_size=4, group_id="configured-four")
    assert group.complete and len(group.trajectories) == 4
    assert len({trace.episode.episode_id for trace in group.trajectories}) == 4
    assert len(list((tmp_path / "workspaces").iterdir())) == 4
    assert all(trace.episode.grade.status == "TEST_FAILED" for trace in group.trajectories)
    assert all(trace.main_generations for trace in group.trajectories)
    assert any(parameter.requires_grad for parameter in model.parameters())
    assert frozen[0].model is sub_model and sub_model is not model
    assert not any(parameter.requires_grad for parameter in sub_model.parameters())


def test_asset_hash_matches_registered_a_format(tmp_path):
    assets = pytest.importorskip("copatch_rl.training.assets")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "a").write_bytes(b"first")
    (tmp_path / "z").write_bytes(b"second")
    assert local_asset_hash(tmp_path) == assets.asset_sha256(tmp_path)


def frozen_condition(task_path, runtime_path, grader_path, group="C"):
    conditions = pytest.importorskip("copatch_rl.evaluation.conditions")
    from copatch_rl.app.evaluation import evaluation_identity
    from copatch_rl.contracts import TaskSpec

    task = TaskSpec.model_validate_json(task_path.read_text())
    identity = evaluation_identity(runtime_path, task_path, grader_path, group)
    entry = conditions.TaskEntry(**identity.pop("task"))
    return conditions.Condition(
        group=group,
        offline=True,
        tasks=(entry,),
        seeds=(42,),
        budget=task.budget,
        entry=conditions.Entry(
            owner="B",
            reference="copatch_rl.app.evaluation:build_evaluation",
            kind="single" if group == "A" else "fixed" if group == "B" else "dynamic",
            availability="mock",
            evidence=None,
        ),
        **identity,
    )


def add_evaluation_adapter(runtime_path):
    pytest.importorskip("copatch_rl.training.lineage")
    adapter = runtime_path.parent / "adapter"
    (adapter / "adapter_model.safetensors").write_bytes(b"hand-written hash fixture, never loaded")
    (adapter / "adapter_config.json").write_text("{}")
    (runtime_path.parent / "adapter" / "copatch_lineage.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "sft",
                "checkpoint_sha256": "a" * 64,
                "completed_steps": 1,
                "adapter_weights_sha256": local_asset_hash(adapter / "adapter_model.safetensors"),
                "adapter_config_sha256": local_asset_hash(adapter / "adapter_config.json"),
                "base_identity": {
                    "model_id": "main-fixture",
                    "revision": "fixture-revision",
                    "sha256": local_asset_hash(runtime_path.parent / "main"),
                    "lora": "f" * 64,
                },
                "source_sft_adapter_sha256": None,
                "source_sft_checkpoint_sha256": None,
            }
        )
    )
    runtime_path.write_text(
        runtime_path.read_text().replace("[main]\n", '[main]\nadapter_path="adapter"\n')
    )


@pytest.mark.parametrize(
    "field", ["main_lora", "public_suite_hash", "prompt_hash", "decoding_hash", "image"]
)
def test_evaluation_rejects_frozen_input_drift_before_model_calls(tmp_path, field):
    pytest.importorskip("copatch_rl.evaluation.behavior")
    from copatch_rl.app.evaluation import build_evaluation

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    condition = frozen_condition(task, runtime, grader)
    if field == "main_lora":
        (tmp_path / "adapter" / "weights.fixture").write_text("changed adapter bytes")
    elif field == "public_suite_hash":
        (tmp_path / "public_suite.json").write_text("{}")
    elif field == "prompt_hash":
        condition.sub_models["coder"] = condition.sub_models["coder"].model_copy(
            update={"prompt_hash": "wrong"}
        )
    elif field == "decoding_hash":
        condition = condition.model_copy(update={"decoding_hash": "wrong"})
    else:
        runtime.write_text(
            runtime.read_text().replace('image="sha256:' + "a" * 64 + '"', 'image="mutable:tag"')
        )
        with pytest.raises(ValueError, match="immutable"):
            build_evaluation(
                {condition.tasks[0].task_id: task},
                runtime,
                {condition.tasks[0].task_id: grader},
                tmp_path / "evaluation",
                "eval",
            )
        return
    harness, _ = build_evaluation(
        {condition.tasks[0].task_id: task},
        runtime,
        {condition.tasks[0].task_id: grader},
        tmp_path / "evaluation",
        "eval",
    )
    with pytest.raises(ValueError, match="frozen"):
        harness(condition, condition.tasks[0], 42)
    assert not (tmp_path / "workspaces").exists()


@pytest.mark.parametrize("docker_mode", [False, True])
def test_evaluation_cli_first_revision_grade_and_attempt_resume(
    tmp_path, monkeypatch, capsys, docker_mode
):
    pytest.importorskip("copatch_rl.evaluation.command")
    if docker_mode and os.environ.get("COPATCH_B_DOCKER_TESTS") != "1":
        pytest.skip("real B/C evaluation Docker opt-in")
    from copatch_rl.evaluation.runner import Attempt
    from copatch_rl.execution import grader as grading
    from copatch_rl.execution.sandbox import ExecutionResult

    from copatch_rl.app import config as app_config
    from copatch_rl.app.evaluation import build_evaluation
    from copatch_rl.harness.execution import CExecutionBackend

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    for suite_path in (tmp_path / "public_suite.json", grader):
        suite = json.loads(suite_path.read_text())
        suite["cases"][0]["args_json"] = "[[0, 0.5]]"
        suite_path.write_text(json.dumps(suite))
    if docker_mode:
        image = os.environ.get("COPATCH_B_DOCKER_IMAGE")
        assert image and image.startswith("sha256:"), "require an existing immutable local image ID"
        runtime.write_text(runtime.read_text().replace("sha256:" + "a" * 64, image))
    else:
        # Explicit process-boundary Mock. No candidate Python executes on the host.
        def execute(snapshot, entrypoint, image, limits, **kwargs):
            wrong = b">= 0" in dict(snapshot.files)["solution.py"]
            return ExecutionResult(
                "EXITED", 0, b"2" if wrong else b"1", False, snapshot.code_hash, image, "fixture"
            )

        original_create = CExecutionBackend.create

        def create(**kwargs):
            return original_create(**kwargs, runner=execute)

        original_grader = grading.Grader
        monkeypatch.setattr(CExecutionBackend, "create", create)
        monkeypatch.setattr(
            grading, "Grader", lambda *a, **kw: original_grader(*a, **kw, runner=execute)
        )
    clients = []

    class ConfiguredDemo(DemoClient):
        def generate_limited(self, *args, **kwargs):
            response = super().generate_limited(*args, **kwargs)
            return response.model_copy(update={"model_revision": "fixture-revision"})

    def local(*args):
        client = ConfiguredDemo("repair")
        clients.append(client)
        return client

    monkeypatch.setattr(app_config, "_local", local)
    condition = frozen_condition(task, runtime, grader)
    condition_path = tmp_path / "condition.json"
    condition_path.write_text(condition.model_dump_json())
    entry = condition.tasks[0]
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "evaluation",
                "output_dir": "results",
                "provenance": "synthetic",
                "tasks": [
                    {
                        "task_id": entry.task_id,
                        "task": "task.json",
                        "grader": "private.json",
                        "family": "counting",
                    }
                ],
                "conditions": [{"path": "condition.json", "runtime": "runtime.toml"}],
            }
        )
    )
    assert main(["evaluate", "--config", str(evaluation)]) == 0, capsys.readouterr().err
    result = json.loads(capsys.readouterr().out)
    assert result["reports"][0]["task_seed_rows"] == 1
    artifacts = tmp_path / "results" / "evaluation" / "C-function-Local" / "runtime"
    first_calls = sum(client.calls for client in clients)
    assert first_calls > 0
    # Rebuild every adapter/store as a new process would: the completed attempt
    # restores frozen snapshots and does not regenerate or reapply candidates.
    harness, grade = build_evaluation(
        {entry.task_id: task}, runtime, {entry.task_id: grader}, artifacts, "evaluation"
    )
    initial = harness(condition, entry, 42, Attempt("evaluation", "C", entry.task_id, 42, 0))
    assert initial.initial_pass is False
    assert initial.public_pass is True
    assert initial.real is False
    assert initial.telemetry["role_calls"]["reviewer"] == 1
    assert grade(initial.submitted_snapshot_id, entry.task_id) == "SUCCESS"
    assert sum(client.calls for client in clients) == first_calls
    retry = harness(condition, entry, 42, Attempt("evaluation", "C", entry.task_id, 42, 1))
    assert retry.episode_id != initial.episode_id
    assert sum(client.calls for client in clients) > first_calls


def test_episode_start_records_environment_seed(tmp_path):
    from copatch_rl.harness.workflow import EpisodeRunner

    runtime, task, config = build_demo(tmp_path, "seed-record")
    runner = EpisodeRunner(runtime)
    runner.run_episode(task, config, episode_id="seed-record")
    start = runner.events.read("seed-record")[0]
    assert start["kind"] == "episode_start"
    assert start["env_seed"] == config.seed


def test_evaluation_workspace_failure_is_journaled_and_protocol_error_is_not_swallowed(
    tmp_path,
    monkeypatch,
):
    pytest.importorskip("copatch_rl.evaluation.runner")
    from copatch_rl.evaluation.runner import Journal, Runner

    from copatch_rl.app import evaluation
    from copatch_rl.harness.events import EventStore

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    condition = frozen_condition(task, runtime, grader)
    entry = condition.tasks[0]
    artifacts = tmp_path / "artifacts"
    harness, grade = evaluation.build_evaluation(
        {entry.task_id: task},
        runtime,
        {entry.task_id: grader},
        artifacts,
        "failure",
    )

    def unavailable(*args, **kwargs):
        raise OSError("private filename must not enter evidence")

    monkeypatch.setattr(evaluation, "load_run", unavailable)
    journal = Journal(tmp_path / "journal.jsonl")
    report = Runner(harness=harness, attempt_harness=harness, grader=grade, journal=journal).run(
        condition, "failure"
    )
    assert len(report.rows) == 1 and report.rows[0].status == "INFRA_ERROR"
    assert report.rows[0].cost is None
    events = EventStore(artifacts).read(report.rows[0].episode_id)
    assert events[0]["error_type"] == "OSError"
    assert "private filename" not in json.dumps(events)

    def invalid(*args, **kwargs):
        raise ValueError("protocol mismatch")

    monkeypatch.setattr(evaluation, "load_run", invalid)
    with pytest.raises(ValueError, match="protocol mismatch"):
        harness(condition, entry, 42)


@pytest.mark.parametrize(
    "section,setting",
    [
        ("run", "context_chars=12000"),
        ("run", "file_bytes=100"),
        ("main", "timeout=1"),
        ("execution.limits", "seconds=1"),
        ("execution.limits", "memory_mb=64"),
        ("prices", "main=[1.0,2.0]"),
    ],
)
def test_evaluation_freezes_effective_runtime_limits(tmp_path, section, setting):
    pytest.importorskip("copatch_rl.execution.workspace")
    from copatch_rl.app.evaluation import evaluation_identity

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    original = evaluation_identity(runtime, task, grader, "C")
    text = runtime.read_text()
    heading = f"[{section}]\n"
    runtime.write_text(
        text.replace(heading, heading + setting + "\n")
        if heading in text
        else text + heading + setting + "\n"
    )
    changed = evaluation_identity(runtime, task, grader, "C")
    assert original["decoding_hash"] != changed["decoding_hash"]


def test_evaluation_identity_normalizes_implicit_runtime_defaults(tmp_path):
    pytest.importorskip("copatch_rl.execution.workspace")
    from copatch_rl.app.evaluation import evaluation_identity

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    original = evaluation_identity(runtime, task, grader, "C")
    runtime.write_text(
        runtime.read_text().replace("[run]\n", "[run]\ncontext_chars=24000\nfile_bytes=128000\n")
        + "[execution.limits]\nseconds=10\ncpus=1\nmemory_mb=128\npids=32\noutput_bytes=65536\n"
    )
    assert original == evaluation_identity(runtime, task, grader, "C")


def test_evaluation_uses_exported_sft_lineage_and_rejects_foreign_base(tmp_path):
    pytest.importorskip("copatch_rl.execution.workspace")
    from copatch_rl.app.evaluation import build_evaluation, evaluation_identity

    task, runtime, grader = inputs(tmp_path)
    add_evaluation_adapter(runtime)
    original = evaluation_identity(runtime, task, grader, "C")
    assert original["sft_origin"] == original["main_lora"]
    with pytest.raises(ValueError, match="GRPO"):
        evaluation_identity(runtime, task, grader, "D")
    path = tmp_path / "adapter" / "copatch_lineage.json"
    lineage = json.loads(path.read_text())
    lineage.update(
        stage="grpo",
        source_sft_adapter_sha256=original["main_lora"],
        source_sft_checkpoint_sha256="b" * 64,
    )
    path.write_text(json.dumps(lineage))
    condition = frozen_condition(task, runtime, grader, group="D")
    assert condition.sft_origin == original["main_lora"]
    assert condition.main_lora != original["main_lora"]
    harness, _ = build_evaluation(
        {condition.tasks[0].task_id: task},
        runtime,
        {condition.tasks[0].task_id: grader},
        tmp_path / "runs",
        "lineage",
    )
    wrong = condition.model_copy(update={"sft_origin": "c" * 64})
    with pytest.raises(ValueError, match="sft_origin"):
        harness(wrong, wrong.tasks[0], 42)
    lineage["base_identity"]["revision"] = "different-base"
    path.write_text(json.dumps(lineage))
    with pytest.raises(ValueError, match="different base"):
        evaluation_identity(runtime, task, grader, "D")


def test_native_local_main_action_supplies_teacher_identity_to_c_sft(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sft_data = pytest.importorskip("copatch_rl.data.manifests")
    from copatch_rl.harness.workflow import EpisodeRunner

    class Tokenizer:
        eos_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            return "fixture"

        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, ids, **kwargs):
            return json.dumps({"tool_name": "submit", "arguments": {"reason": "fixture"}})

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = transformers.Qwen3ForCausalLM(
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
    runtime, task, config = build_demo(tmp_path, "teacher")
    runtime.main_client = LocalModelClient(
        LocalConfig(
            "fixture/teacher",
            "tokenizer-revision",
            role_group="main",
            max_new_tokens=1,
            do_sample=True,
        ),
        model=model,
        tokenizer=Tokenizer(),
    )
    runner = EpisodeRunner(runtime)
    runner.run_episode(task, config, episode_id="teacher")
    actions = [e for e in runner.events.read("teacher") if e["kind"] == "action"]
    assert len(actions) == 1 and actions[0]["teacher_model_id"] == "fixture/teacher"
    assert (
        actions[0]["teacher_revision"] == actions[0]["tokenizer_revision"] == "tokenizer-revision"
    )
    reviews = {
        actions[0]["event_id"]: sft_data.SFTReview(acceptance="accepted", reason="fixture review")
    }
    rows = sft_data.extract_sft_decisions(
        tmp_path, "traces/teacher.jsonl", reviews=reviews, split="train", provenance="synthetic"
    )
    assert len(rows) == 1
    assert rows[0]["teacher_model_id"] == "fixture/teacher"
    assert rows[0]["input_ids"] == list(actions[0]["main_generation"]["input_ids"])
    assert rows[0]["generated_ids"] == list(actions[0]["main_generation"]["generated_ids"])
    assert rows[0]["loss_mask"] == list(actions[0]["main_generation"]["loss_mask"])
