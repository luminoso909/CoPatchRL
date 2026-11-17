"""Run frozen evaluation conditions from local, host-controlled configuration."""

import hashlib
import json
import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from copatch_rl.evaluation.conditions import Condition, validate_pair
from copatch_rl.evaluation.reports import write_comparison_report, write_report
from copatch_rl.evaluation.runner import Journal, Runner, evaluation_lock
from copatch_rl.execution.workspace import _checked, _identifier


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Task(_Record):
    task_id: str = Field(min_length=1)
    task: str
    grader: str
    family: str = Field(min_length=1)


class _Condition(_Record):
    path: str
    runtime: str


class EvaluationConfig(_Record):
    schema_version: Literal[1] = 1
    run_id: str
    output_dir: str
    provenance: Literal["synthetic", "real"]
    max_attempts: int = Field(default=1, ge=1, le=10, strict=True)
    tasks: tuple[_Task, ...] = Field(min_length=1)
    conditions: tuple[_Condition, ...] = Field(min_length=1)


def _path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return _checked(path.absolute() if path.is_absolute() else (base / path).absolute())


def run_evaluation(config_path: Path, *, build_evaluation: Callable | None = None) -> dict:
    """Run installed B runtimes; an explicit callable seam supports fixture tests.

    Configuration cannot choose Python imports. Only the frozen application bridge
    constructs runtimes. The report persists measurement provenance and failures.
    """
    path = _checked(Path(config_path).absolute())
    raw = path.read_bytes()
    data = json.loads(raw) if path.suffix == ".json" else tomllib.loads(raw.decode())
    settings = EvaluationConfig.model_validate(data)
    _identifier(settings.run_id)
    output = _path(path.parent, settings.output_dir) / settings.run_id
    with evaluation_lock(output / ".evaluation.lock"):
        return _run_locked(path, settings, build_evaluation)


def _run_locked(path: Path, settings: EvaluationConfig, build_evaluation: Callable | None) -> dict:
    base = path.parent
    if len({task.task_id for task in settings.tasks}) != len(settings.tasks):
        raise ValueError("duplicate configured task ID")
    task_paths = {task.task_id: _path(base, task.task) for task in settings.tasks}
    graders = {task.task_id: _path(base, task.grader) for task in settings.tasks}
    families = {task.task_id: task.family for task in settings.tasks}
    declarations = [
        (
            Condition.model_validate_json(_path(base, item.path).read_bytes()),
            _path(base, item.runtime),
        )
        for item in settings.conditions
    ]
    keys = [(condition.group, condition.layer, condition.mode) for condition, _ in declarations]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate condition/layer/mode")
    by_stratum = {}
    for condition, _ in declarations:
        if any(entry.task_id not in task_paths for entry in condition.tasks):
            raise ValueError("unregistered evaluation task")
        by_stratum.setdefault((condition.layer, condition.mode), {})[condition.group] = condition
    for conditions in by_stratum.values():
        if "C" in conditions and "D" in conditions:
            validate_pair(conditions["C"], conditions["D"])

    # Resume is allowed only against exactly the same inputs and frozen configs.
    paths = [path, *task_paths.values(), *graders.values()]
    paths += [_path(base, item.path) for item in settings.conditions]
    paths += [runtime for _, runtime in declarations]
    identity = {str(item): hashlib.sha256(item.read_bytes()).hexdigest() for item in paths}
    output = _path(base, settings.output_dir) / settings.run_id
    output.mkdir(parents=True, exist_ok=True)
    registration = output / "input_identity.json"
    if registration.exists() and json.loads(registration.read_bytes()) != identity:
        raise ValueError("evaluation inputs changed since registration")
    if not registration.exists():
        registration.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")
    if build_evaluation is None:
        from copatch_rl.app.evaluation import build_evaluation

    reports, all_records = [], {}
    synthetic = settings.provenance == "synthetic"
    for condition, runtime in declarations:
        slug = f"{condition.group}-{condition.layer}-{condition.mode}"
        directory = output / slug
        chosen = {entry.task_id for entry in condition.tasks}
        harness, grader = build_evaluation(
            {key: value for key, value in task_paths.items() if key in chosen},
            runtime,
            {key: value for key, value in graders.items() if key in chosen},
            directory / "runtime",
            settings.run_id,
        )
        runner = Runner(
            harness=harness,
            attempt_harness=harness,
            grader=grader,
            journal=Journal(directory / "attempts.jsonl"),
            max_attempts=settings.max_attempts,
        )
        report = runner.run(condition, settings.run_id)
        if not synthetic and report.mock_rows:
            raise ValueError("synthetic results cannot be reported as real")
        records = [
            replace(
                row.task_record(families[row.attempt.task_id]),
                layer=condition.layer,
                mode=condition.mode,
            )
            for row in report.rows
        ]
        all_records.setdefault(condition.group, []).extend(records)
        written = write_report(
            directory,
            run_id=settings.run_id,
            condition=condition.group,
            protocol=condition.model_dump(mode="json"),
            records=records,
            mock=synthetic or bool(report.mock_rows),
        )
        reports.append(
            {
                "condition": slug,
                "task_seed_rows": len(records),
                "total_attempts": report.total_attempts,
                "cost": report.cost,
                "files": {name: str(value) for name, value in written.items()},
            }
        )
    figures = write_comparison_report(output, all_records, mock=synthetic)
    return {
        "run_id": settings.run_id,
        "reports": reports,
        "comparison": {key: str(value) for key, value in figures.items()},
    }
