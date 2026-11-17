"""Bind frozen evaluation declarations to actual configured B/C runtime inputs."""

from __future__ import annotations

import hashlib
import json
import tomllib
import uuid
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from copatch_rl.agents.prompts import prompt
from copatch_rl.app.config import load_run, local_settings, require_image_digest, task_asset_path
from copatch_rl.app.identity import validate_run_id
from copatch_rl.contracts import Action, ErrorCode, Role, RunConfig, TaskSpec
from copatch_rl.core.registry import MAIN_TOOLS, SINGLE_TOOLS
from copatch_rl.harness.evaluation import EvaluationAdapter
from copatch_rl.harness.events import EventStore, storage_lock
from copatch_rl.harness.execution import checked_paths, source_hash
from copatch_rl.harness.workflow import EpisodeRunner
from copatch_rl.models.api_client import HTTPConfig
from copatch_rl.models.local_qwen import local_asset_hash


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _code_hash(*paths: str) -> str:
    root = Path(__file__).resolve().parents[1]
    files = []
    for relative in paths:
        path = root / relative
        files.extend(path.rglob("*.py") if path.is_dir() else [path])
    return _digest(
        {path.relative_to(root).as_posix(): local_asset_hash(path) for path in sorted(set(files))}
    )


def _tokenizer_hash(root: Path) -> str:
    files = [
        path
        for path in sorted(root.iterdir())
        if path.is_file()
        and (
            path.name.startswith(
                ("tokenizer", "vocab", "merges", "special_tokens", "chat_template")
            )
            or path.suffix == ".model"
        )
    ]
    if not files:
        raise ValueError("registered model has no tokenizer assets")
    return _digest({path.name: local_asset_hash(path) for path in files})


def _sft_origin(main: Any, adapter_hash: str, group: str) -> str:
    """Bind the declared comparison to A's content-addressed training export."""
    from copatch_rl.training.lineage import load_lineage

    lineage = load_lineage(Path(main.adapter_path)).model_dump()
    identity = lineage.get("base_identity", {})
    if any(
        identity.get(key) != expected
        for key, expected in {
            "model_id": main.model_id,
            "revision": main.revision,
            "sha256": local_asset_hash(Path(main.model_path)),
        }.items()
    ):
        raise ValueError("Main adapter lineage belongs to a different base asset")
    source = lineage.get("source_sft_adapter_sha256")
    checkpoint = lineage.get("source_sft_checkpoint_sha256")
    if group == "C":
        if lineage.get("stage") != "sft" or source is not None or checkpoint is not None:
            raise ValueError("C must use an exported SFT adapter")
        return adapter_hash
    if lineage.get("stage") != "grpo":
        raise ValueError("D must use a GRPO adapter with verified SFT lineage")
    return source


def evaluation_identity(
    runtime_path: Path, task_path: Path, grader_path: Path, group: str
) -> dict[str, Any]:
    """Compute frozen values from local files without loading models or executing code.

    This helper is also the protocol-construction entry point. Suite hashes are
    SHA-256 of the exact JSON files; model versions include their content digest.
    A frozen condition must retain these values, not recompute them after running.
    """
    from copatch_rl.execution.sandbox import Limits
    from copatch_rl.execution.workspace import _checked

    if group not in {"A", "B", "C", "D"}:
        raise ValueError("unknown evaluation group")
    runtime_path, task_path, grader_path = map(Path, (runtime_path, task_path, grader_path))
    base = runtime_path.resolve().parent
    with runtime_path.open("rb") as stream:
        values = tomllib.load(stream)
    run, execution = values["run"], values["execution"]
    workflow = {"A": "single", "B": "fixed", "C": "dynamic", "D": "dynamic"}[group]
    if run.get("workflow", "dynamic") != workflow:
        raise ValueError("configured workflow differs from the evaluation group")
    if "factory" in execution:
        raise ValueError("frozen evaluation requires built-in registered execution")
    task = TaskSpec.model_validate_json(task_path.read_text(encoding="utf-8"))
    readable = checked_paths(execution.get("readable_files", task.allowed_files))
    additions = checked_paths(execution.get("new_files", ()))
    initial = task_asset_path(execution["initial_root"], base, task_path)
    source = {name: _checked(initial / name).read_bytes() for name in readable - additions}
    mode = run["mode"]
    roles = (Role.CODER,) if group == "A" else (Role.PLANNER, Role.CODER, Role.REVIEWER)
    sub_values = dict(values["sub"])
    if mode == "local":
        sub = local_settings(sub_values, base, "sub")
        if sub.model_path is None:
            raise ValueError("evaluation requires registered local Sub assets")
        sub_revision = f"{sub.model_id}@{sub.revision}#{local_asset_hash(Path(sub.model_path))}"
        sub_temperature = sub.temperature if sub.do_sample else 0.0
    elif mode == "hybrid":
        if sub_values.pop("backend", "http") != "http":
            raise ValueError("Hybrid evaluation requires the HTTP Sub backend")
        sub = HTTPConfig(**sub_values)
        sub_revision = f"http:{sub.model}"
        sub_temperature = sub.temperature
    else:
        raise ValueError("unknown runtime mode")
    sub_models = {
        role.value: {
            "model_revision": sub_revision,
            "prompt_hash": hashlib.sha256(prompt(role, single=group == "A").encode()).hexdigest(),
            "temperature": sub_temperature,
            "output_limit": sub.max_new_tokens,
            "log_version": "copatch-jsonl-v1",
        }
        for role in roles
    }
    main_base = tokenizer = adapter = sft_origin = None
    main_decode = None
    if group in {"C", "D"}:
        main = local_settings(values["main"], base, "main")
        if main.model_path is None or main.adapter_path is None:
            raise ValueError("dynamic evaluation requires registered Main base and adapter")
        main_base = f"{main.model_id}@{main.revision}#{local_asset_hash(Path(main.model_path))}"
        tokenizer = _tokenizer_hash(Path(main.model_path))
        adapter = local_asset_hash(Path(main.adapter_path))
        sft_origin = _sft_origin(main, adapter, group)
        main_decode = asdict(main)
        for key in ("model_path", "adapter_path", "model_id", "revision"):
            main_decode.pop(key, None)
    offered = SINGLE_TOOLS if group == "A" else MAIN_TOOLS
    sub_decode = asdict(sub)
    for key in ("model_path", "adapter_path", "api_key_env", "model_id", "revision", "model"):
        sub_decode.pop(key, None)
    return {
        "layer": "repo" if task.kind in {"repo", "repo_repair", "repository"} else "function",
        "mode": mode.capitalize(),
        "main_base": main_base,
        "tokenizer": tokenizer,
        "main_lora": adapter,
        "sft_origin": sft_origin,
        "sub_models": sub_models,
        "tools": tuple(tool.value for tool in offered),
        "tool_schema_hash": _digest({tool.value: Action.argument_schema(tool) for tool in offered}),
        "harness_version": _code_hash("agents", "core", "harness", "models", "app"),
        "test_interface_version": _code_hash(
            "contracts.py", "execution/public_tests.py", "execution/repository_tests.py"
        ),
        "error_rules_hash": _digest([error.value for error in ErrorCode]),
        "termination_hash": _code_hash("harness/workflow.py"),
        "grader_version": _code_hash("execution/grader.py", "execution/sandbox.py"),
        "statistics_hash": _code_hash("evaluation"),
        "decoding_hash": _digest(
            {
                "main": main_decode,
                "sub": sub_decode,
                "context_chars": run.get("context_chars", 24000),
                "file_bytes": run.get("file_bytes", 128000),
                "execution_limits": asdict(Limits(**execution.get("limits", {}))),
                "readable_files": sorted(readable | additions),
                "new_files": sorted(additions),
                "prices": {
                    role: [float(value) for value in pair]
                    for role, pair in sorted(values.get("prices", {}).items())
                },
            }
        ),
        "task": {
            "task_id": task.task_id,
            "snapshot_hash": source_hash(source),
            "allowed_files": task.allowed_files,
            "public_suite_hash": local_asset_hash(
                task_asset_path(execution["public_suite"], base, task_path)
            ),
            "private_suite_hash": local_asset_hash(grader_path),
            "image_digest": require_image_digest(execution["image"]),
        },
    }


def _same_hash(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.removeprefix("sha256:") == right.removeprefix("sha256:")
    return left == right


def build_evaluation(
    task_paths: Mapping[str, Path],
    runtime_path: Path,
    grader_paths: Mapping[str, Path],
    artifacts: Path,
    run_id: str,
) -> tuple[Any, Any]:
    """Create host-only callbacks for C's journaled, frozen evaluation runner."""
    from copatch_rl.evaluation.behavior import summarize_events
    from copatch_rl.evaluation.runner import Outcome
    from copatch_rl.execution.grader import Grader, load_task
    from copatch_rl.execution.sandbox import Limits

    validate_run_id(run_id)
    if set(task_paths) != set(grader_paths):
        raise ValueError("every evaluation task requires exactly one private grading registry")
    runtime_path, artifacts = Path(runtime_path).resolve(), Path(artifacts)
    tasks = {
        key: TaskSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))
        for key, path in task_paths.items()
    }
    if any(key != task.task_id for key, task in tasks.items()):
        raise ValueError("evaluation task registry identity mismatch")
    with runtime_path.open("rb") as stream:
        settings = tomllib.load(stream)
    execution = settings["execution"]
    snapshots: dict[str, Any] = {}
    private = {key: load_task(Path(path)) for key, path in grader_paths.items()}
    if any(task.task_id != key for key, task in private.items()):
        raise ValueError("private grading task identity mismatch")
    grader = Grader(
        snapshots,
        private,
        require_image_digest(execution["image"]),
        Limits(**execution.get("limits", {})),
    )
    registered_paths = {
        runtime_path,
        *(Path(path) for path in task_paths.values()),
        *(Path(path) for path in grader_paths.values()),
    }
    fingerprints = {path: path.read_bytes() for path in registered_paths}

    def check_inputs() -> None:
        if any(path.read_bytes() != content for path, content in fingerprints.items()):
            raise ValueError("registered evaluation task, runtime or private suite changed")

    def harness(condition: Any, entry: Any, seed: int, attempt: Any = None) -> Any:
        check_inputs()
        task = tasks[entry.task_id]
        actual = evaluation_identity(
            runtime_path, task_paths[entry.task_id], grader_paths[entry.task_id], condition.group
        )
        for key, value in actual.items():
            if key == "task":
                if any(
                    not _same_hash(getattr(entry, field), expected)
                    for field, expected in value.items()
                ):
                    raise ValueError("task assets differ from the frozen condition")
            elif not _same_hash(getattr(condition, key), value):
                # Pydantic nested records need a plain mapping for comparison.
                observed = getattr(condition, key)
                if key != "sub_models" or {k: v.model_dump() for k, v in observed.items()} != value:
                    raise ValueError(f"runtime differs from frozen condition: {key}")
        if task.budget != condition.budget:
            raise ValueError("task budget differs from the frozen condition")
        identity = [run_id, condition.group, condition.layer, condition.mode, entry.task_id, seed]
        if attempt is None:
            identity.append(uuid.uuid4().hex)
        else:
            if (attempt.run_id, attempt.condition, attempt.task_id, attempt.seed) != (
                run_id,
                condition.group,
                entry.task_id,
                seed,
            ):
                raise ValueError("attempt identity differs from evaluation request")
            identity.append(attempt.attempt)
        episode_id = "eval-" + _digest(identity)[:48]
        artifacts.mkdir(parents=True, exist_ok=True)
        with storage_lock(artifacts / f".{episode_id}.lock"):
            restoring = (artifacts / "checkpoints" / f"{episode_id}.json").exists()
            try:
                runtime, loaded, configured = load_run(
                    Path(task_paths[entry.task_id]),
                    runtime_path,
                    episode_id,
                    artifacts,
                    resume=restoring,
                    snapshot_store=snapshots,
                )
            except OSError as exc:
                # Registered inputs passed validation; an unavailable workspace is
                # an operational attempt, not a reason to drop this task. Keep only
                # the exception type, never private filenames or candidate content.
                EventStore(artifacts).append(
                    episode_id,
                    "host_initialization_failure",
                    task_id=task.task_id,
                    error_type=type(exc).__name__,
                    ended_by=ErrorCode.INFRA_ERROR.value,
                    attempt=None if attempt is None else attempt.attempt,
                )
                return Outcome(
                    None,
                    entry.snapshot_hash,
                    ErrorCode.INFRA_ERROR.value,
                    None,
                    True,
                    episode_id=episode_id,
                )
            if loaded != task:
                raise ValueError("task changed during evaluation runtime construction")
            config = RunConfig(
                mode=configured.mode, policy_version=configured.policy_version, seed=seed
            )
            runner = EpisodeRunner(runtime)
            if restoring:
                saved = runner.checkpoints.load(episode_id)
                if saved["config"] != config.model_dump(mode="json") or saved[
                    "task"
                ] != task.model_dump(mode="json"):
                    raise ValueError("resumed evaluation identity differs from frozen request")
            episode = (
                runner.resume_episode(episode_id)
                if restoring
                else runner.run_episode(task, config, episode_id=episode_id)
            )
            events = runner.events.read(episode_id)
            for role, revision in episode.model_revisions.items():
                if role == Role.MAIN:
                    expected_revision = settings["main"]["revision"]
                elif configured.mode == "local":
                    expected_revision = settings["sub"]["revision"]
                else:
                    expected_revision = f"unversioned:{settings['sub']['model']}"
                if revision != expected_revision:
                    raise ValueError("returned model identity differs from frozen runtime")
            synthetic = next(
                event["synthetic"] for event in events if event["kind"] == "episode_start"
            )
            adapter = EvaluationAdapter(
                lambda _task, _config: episode,
                task_resolver=lambda _entry: task,
                config_resolver=lambda _condition, _seed: config,
                initial_hash=lambda _episode: runtime.backend.initial_hash,
                real=lambda _episode: not synthetic,
            )
            outcome = adapter(condition, entry, seed)
            first_id = getattr(runtime.backend, "first_revision_snapshot_id", None)
            initial_pass = None
            if first_id is not None:
                status = str(grader.score(first_id, task.task_id).status)
                if status != "INFRA_ERROR":
                    initial_pass = status == "SUCCESS"
            telemetry = summarize_events(events)
            return replace(
                outcome,
                initial_pass=initial_pass,
                public_pass=telemetry.get("public_pass"),
                telemetry=telemetry,
            )

    def grade(snapshot_id: str, task_id: str) -> str:
        check_inputs()
        return str(grader.score(snapshot_id, task_id).status)

    return harness, grade
