"""CLI for agent runs, replay and local asset verification."""

import argparse
import hashlib
import json
import sys
import tomllib
import uuid
from pathlib import Path
from typing import Any

from copatch_rl.app.config import load_run
from copatch_rl.app.demo import build_demo
from copatch_rl.app.identity import validate_run_id
from copatch_rl.app.service import RunService
from copatch_rl.app.web import make_server
from copatch_rl.harness.checkpoints import CheckpointStore
from copatch_rl.harness.events import storage_lock
from copatch_rl.harness.state_db import StateDB
from copatch_rl.harness.workflow import EpisodePaused, EpisodeRunner

try:
    from copatch_rl.training.assets import add_verify_arguments, verify_command
except ModuleNotFoundError as error:
    if error.name not in {"copatch_rl.training", "copatch_rl.training.assets"}:
        raise
    add_verify_arguments = verify_command = None


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configured_service(
    task_path: Path, config_path: Path, artifacts: Path | None = None
) -> RunService:
    task_path, config_path = task_path.resolve(), config_path.resolve()
    if artifacts is None:
        with config_path.open("rb") as stream:
            configured = tomllib.load(stream)["run"].get("artifacts", "artifacts")
        artifacts = Path(configured).expanduser()
        if not artifacts.is_absolute():
            artifacts = config_path.parent / artifacts
    descriptor = {
        "source": "configured",
        "task_path": str(task_path),
        "config_path": str(config_path),
        "task_sha256": _digest(task_path),
        "config_sha256": _digest(config_path),
    }

    def factory(run_id: str, request: dict[str, Any]):
        _check_descriptor(descriptor)
        return load_run(task_path, config_path, run_id, artifacts)

    return RunService(artifacts, factory=factory, descriptor=descriptor)


def _check_descriptor(descriptor: dict[str, Any]) -> None:
    for key in ("task", "config"):
        if _digest(Path(descriptor[f"{key}_path"])) != descriptor[f"{key}_sha256"]:
            raise ValueError("registered task or configuration changed")


def resume(artifacts: Path, episode_id: str, pause_after_steps: int | None = None) -> dict:
    validate_run_id(episode_id)
    with storage_lock(artifacts / f".resume-{episode_id}.lock"):
        db = StateDB(artifacts / "app.sqlite3")
        claim = db.get_run(episode_id)
        if claim is None or claim["status"] == "failed":
            raise ValueError("resume requires an existing running or paused request")
        metadata = CheckpointStore(artifacts / "requests").load(episode_id)
        descriptor, request = metadata["descriptor"], metadata["request"]
        if descriptor["source"] == "demo":
            runtime, _, _ = build_demo(artifacts, episode_id, request["path"], request["workflow"])
        elif descriptor["source"] == "configured":
            _check_descriptor(descriptor)
            runtime, _, _ = load_run(
                Path(descriptor["task_path"]),
                Path(descriptor["config_path"]),
                episode_id,
                artifacts,
                resume=True,
            )
        else:
            raise ValueError("unsupported request descriptor")
        try:
            record = EpisodeRunner(runtime).resume_episode(
                episode_id, pause_after_steps=pause_after_steps
            )
            result = record.model_dump(mode="json")
        except EpisodePaused:
            result = {"episode_id": episode_id, "paused": True}
        db.finish_run(episode_id, result, resumed=True)
        return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m copatch_rl.app")
    commands = parser.add_subparsers(dest="command", required=True)
    if add_verify_arguments is not None:
        assets = commands.add_parser("assets", help="Check registered local assets")
        asset_commands = assets.add_subparsers(dest="asset_command", required=True)
        verify = asset_commands.add_parser("verify", help="Check revisions and SHA-256 digests")
        add_verify_arguments(verify)
    demo = commands.add_parser("demo", help="Run a synthetic fixture; executes no candidate Python")
    demo.add_argument("--path", choices=["direct", "repair"], default="direct")
    demo.add_argument("--workflow", choices=["dynamic", "fixed", "single"], default="dynamic")
    demo.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    demo.add_argument("--run-id", default=None)
    demo.add_argument("--pause-after-steps", type=int)
    run = commands.add_parser("run", help="Run a registered task with Local/Hybrid configuration")
    run.add_argument("--task", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--artifacts", type=Path)
    run.add_argument("--run-id", default=None)
    run.add_argument("--pause-after-steps", type=int)
    train = commands.add_parser("train", help="Run configured Main-only SFT or GRPO")
    train.add_argument("--stage", choices=["sft", "grpo"], required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Evaluate a frozen task/condition manifest")
    evaluate.add_argument("--config", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Read recorded output without model calls")
    inspect.add_argument("episode_id", nargs="?")
    inspect.add_argument("--episode-id", dest="named_episode_id")
    inspect.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    inspect.add_argument("--events", action="store_true")
    restore = commands.add_parser("resume", help="Resume a committed action boundary")
    restore.add_argument("episode_id")
    restore.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    restore.add_argument("--pause-after-steps", type=int)
    serve = commands.add_parser("serve", help="Start the loopback-only web application")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--artifacts", type=Path)
    serve.add_argument("--task", type=Path)
    serve.add_argument("--config", type=Path)
    return parser


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _result_code(row: dict) -> int:
    if row["status"] == "failed":
        return 1
    result = row.get("result") or {}
    return 0 if result.get("paused") or result.get("ended_by") == "SUBMITTED" else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    service = None
    try:
        if args.command == "assets" and verify_command is not None:
            return verify_command(args)
        if args.command == "train":
            from copatch_rl.training.runner import run_training

            _print(run_training(args.config, stage=args.stage, resume=args.resume))
            return 0
        if args.command == "evaluate":
            from copatch_rl.evaluation.command import run_evaluation

            _print(run_evaluation(args.config))
            return 0
        if args.command in {"demo", "run"}:
            if args.command == "demo":
                service = RunService(args.artifacts)
                request = {"path": args.path, "workflow": args.workflow}
            else:
                service = configured_service(args.task, args.config, args.artifacts)
                request = {}
            if args.pause_after_steps is not None:
                request["pause_after_steps"] = args.pause_after_steps
            run_id = args.run_id or uuid.uuid4().hex
            row = service.submit(run_id, request, background=False)
            inspected = service.inspect(run_id)
            _print(
                {
                    "request": row,
                    "record": inspected["record"],
                    "checkpoint_sources": inspected["checkpoint_sources"],
                }
            )
            return _result_code(row)
        if args.command == "inspect":
            if bool(args.episode_id) == bool(args.named_episode_id):
                raise ValueError("provide exactly one episode ID")
            service = RunService(args.artifacts)
            result = service.inspect(args.episode_id or args.named_episode_id)
            if not args.events:
                result["event_count"] = len(result.pop("events"))
            _print(result)
            return 0
        if args.command == "resume":
            result = resume(args.artifacts, args.episode_id, args.pause_after_steps)
            _print(result)
            return 0 if result.get("paused") or result.get("ended_by") == "SUBMITTED" else 1
        if bool(args.task) != bool(args.config):
            raise ValueError("serve requires both task and config, or neither")
        service = (
            configured_service(args.task, args.config, args.artifacts)
            if args.task
            else RunService(args.artifacts or Path("artifacts"))
        )
        server = make_server(service, args.host, args.port)
        print(f"CoPatch-RL: http://{args.host}:{server.server_port}", file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(json.dumps({"error": type(error).__name__}), file=sys.stderr)
        return 2
    finally:
        if service is not None:
            service.close()
