"""Connect A's Main-only optimizer to independent B/C runtime episodes."""

import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

from copatch_rl.app.config import _local, load_run, local_settings, require_image_digest
from copatch_rl.contracts import RunConfig, TaskSpec
from copatch_rl.harness.workflow import EpisodeRunner
from copatch_rl.models.local_qwen import LocalModelClient


def build_training_task(
    task_path: Path,
    runtime_config_path: Path,
    grader_path: Path,
    *,
    model: Any,
    tokenizer: Any,
    artifacts: Path,
    temperature: float,
    top_p: float,
    client_cache: dict[Any, LocalModelClient] | None = None,
) -> tuple[Any, TaskSpec, RunConfig]:
    """Share policy weights; isolate every rollout's workspace, log and session.

    A verifies the injected Main's registered identity and owns adapter loading.
    This bridge only constructs clients/runners and calls the private C grader
    after an episode ends. It never exposes grading tasks to model context.
    """
    from copatch_rl.execution.grader import Grader, load_task
    from copatch_rl.execution.sandbox import Limits
    from copatch_rl.training.rollout import TrainingAdapter

    task_path, runtime_config_path, grader_path = (
        Path(path).resolve() for path in (task_path, runtime_config_path, grader_path)
    )
    task = TaskSpec.model_validate_json(task_path.read_text(encoding="utf-8"))
    with runtime_config_path.open("rb") as stream:
        values = tomllib.load(stream)
    run_values = dict(values["run"])
    if run_values.get("workflow", "dynamic") != "dynamic":
        raise ValueError("GRPO requires the dynamic Main workflow")
    config = RunConfig.model_validate(
        {key: run_values[key] for key in ("mode", "policy_version", "seed")}
    )
    if task.split != "train" or config.mode != "local":
        raise ValueError("GRPO requires Local Train tasks")
    settings = local_settings(values["main"], runtime_config_path.parent, "main")
    if settings.adapter_path is not None:
        raise ValueError("A owns training adapter loading; runtime adapter_path must be absent")
    parameter = next(model.parameters())
    if (
        str(parameter.device) != settings.device
        or str(parameter.dtype).split(".")[-1] != settings.dtype
    ):
        raise ValueError("Main device/dtype differs from its training runtime configuration")
    main = LocalModelClient(
        replace(settings, do_sample=True, temperature=temperature, top_p=top_p),
        model=model,
        tokenizer=tokenizer,
    )
    sub_settings = local_settings(values["sub"], runtime_config_path.parent, "sub")
    if client_cache is not None and sub_settings in client_cache:
        sub = client_cache[sub_settings]
    else:
        sub = _local(values["sub"], runtime_config_path.parent, "sub")
        if client_cache is not None:
            client_cache[sub_settings] = sub
    execution = values["execution"]
    if "factory" in execution:
        raise ValueError("training requires the built-in registered execution configuration")
    snapshots: dict[str, Any] = {}
    private_task = load_task(grader_path)
    if private_task.task_id != task.task_id:
        raise ValueError("private grading task identity differs from training task")
    grader = Grader(
        snapshots,
        {task.task_id: private_task},
        require_image_digest(execution["image"]),
        Limits(**execution.get("limits", {})),
    )
    fingerprints = {
        path: path.read_bytes() for path in (task_path, runtime_config_path, grader_path)
    }

    def make_runner(requested: TaskSpec, run_config: RunConfig, episode_id: str) -> EpisodeRunner:
        if requested != task or run_config.mode != config.mode:
            raise ValueError("rollout request differs from the registered training task")
        if any(path.read_bytes() != content for path, content in fingerprints.items()):
            raise ValueError("training task, runtime or private suite changed during the run")
        runtime, loaded, _ = load_run(
            task_path,
            runtime_config_path,
            episode_id,
            Path(artifacts),
            main_client=main,
            sub_client=sub,
            snapshot_store=snapshots,
        )
        if loaded != task:
            raise ValueError("training task changed during runtime construction")
        return EpisodeRunner(runtime)

    # Only public TaskSpec/RunConfig leave this host-side bridge; private cases
    # remain captured by the scorer and never enter the EpisodeRunner.
    return TrainingAdapter(make_runner, grader.score), task, config
