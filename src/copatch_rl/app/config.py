"""Host-controlled TOML configuration for local/hybrid runs and registered C suites."""

import importlib
import json
import tomllib
from pathlib import Path
from typing import Any

from copatch_rl.app.identity import validate_run_id
from copatch_rl.contracts import Role, RunConfig, TaskSpec
from copatch_rl.harness.execution import CExecutionBackend, checked_paths
from copatch_rl.harness.workflow import Runtime
from copatch_rl.models import HTTPConfig, LocalConfig, LocalModelClient, OpenAICompatibleClient


def _path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _local(values: dict[str, Any], base: Path, role_group: str) -> LocalModelClient:
    options = dict(values)
    if options.pop("backend", "local") != "local":
        raise ValueError("Main and local frozen clients require a local backend")
    if options.get("role_group", role_group) != role_group:
        raise ValueError("configured role group differs from client ownership")
    options["role_group"] = role_group
    for key in ("model_path", "adapter_path"):
        if options.get(key) is not None:
            options[key] = _path(options[key], base)
    return LocalModelClient(LocalConfig(**options))


def load_run(
    task_path: Path,
    config_path: Path,
    run_id: str,
    artifacts_override: Path | None = None,
    *,
    resume: bool = False,
) -> tuple[Runtime, TaskSpec, RunConfig]:
    """Construct adapters without downloading weights or executing candidate source."""
    validate_run_id(run_id)
    task = TaskSpec.model_validate(json.loads(Path(task_path).read_text(encoding="utf-8")))
    config_path = Path(config_path).resolve()
    with config_path.open("rb") as stream:
        settings = tomllib.load(stream)
    if set(settings) - {"run", "main", "sub", "execution", "prices"}:
        raise ValueError("unknown top-level runtime configuration section")
    base = config_path.parent
    run = dict(settings["run"])
    workflow = run.pop("workflow", "dynamic")
    configured_artifacts = _path(run.pop("artifacts", "artifacts"), base)
    artifacts = configured_artifacts if artifacts_override is None else artifacts_override
    context_chars, file_bytes = run.pop("context_chars", 24000), run.pop("file_bytes", 128000)
    config = RunConfig.model_validate(run)
    main = _local(settings["main"], base, "main")
    sub_values = dict(settings["sub"])
    sub_backend = sub_values.pop("backend", "local")
    if config.mode == "local":
        if sub_backend != "local":
            raise ValueError("local mode requires a local frozen Sub backend")
        sub = _local(sub_values, base, "sub")
    else:
        if sub_backend != "http":
            raise ValueError("hybrid mode requires an HTTP frozen Sub backend")
        sub = OpenAICompatibleClient(HTTPConfig(**sub_values))
    execution = dict(settings["execution"])
    readable = execution.get("readable_files", list(task.allowed_files))
    if "factory" in execution:
        # This import is chosen by the trusted CLI config, never by a model or HTTP payload.
        module, separator, name = execution.pop("factory").partition(":")
        if not separator or not name.isidentifier():
            raise ValueError("execution factory must be module:function")
        factory = getattr(importlib.import_module(module), name)
        backend = factory(
            task=task, run_id=run_id, config=execution, config_dir=base, resume=resume
        )
    else:
        from copatch_rl.execution.fixtures import load_suite
        from copatch_rl.execution.sandbox import Limits

        suite = load_suite(_path(execution.pop("public_suite"), base))
        if suite.task_id != task.task_id or suite.suite_id != task.public_suite_id:
            raise ValueError("public suite does not belong to the task")
        root = _path(execution.pop("root", "workspaces"), base)
        initial = _path(execution.pop("initial_root"), base)
        readable = execution.pop("readable_files", list(task.allowed_files))
        image = execution.pop("image")
        new_files = checked_paths(execution.pop("new_files", []))
        if not new_files <= set(task.allowed_files):
            raise ValueError("new files must be authorized by the task")
        readable = checked_paths(readable) | new_files
        limits = Limits(**execution.pop("limits", {}))
        if execution:
            raise ValueError("unknown execution configuration field")
        backend = CExecutionBackend.create(
            task_id=task.task_id,
            workspace_id=run_id,
            root=root,
            initial_root=initial,
            readable_files=readable - new_files,
            allowed_files=set(task.allowed_files) - new_files,
            suite_id=task.public_suite_id,
            suites={suite.suite_id: suite},
            image=image,
            limits=limits,
            new_files=new_files,
            resume=resume,
        )
    prices = {Role(role): tuple(value) for role, value in settings.get("prices", {}).items()}
    if any(len(value) != 2 for value in prices.values()):
        raise ValueError("each price requires input/output USD per million tokens")
    runtime = Runtime(
        main,
        {role: sub for role in (Role.PLANNER, Role.CODER, Role.REVIEWER)},
        backend,
        Path(artifacts),
        workflow=workflow,
        context_chars=context_chars,
        file_bytes=file_bytes,
        prices=prices,
        readable_files=tuple(sorted(readable)),
    )
    return runtime, task, config
