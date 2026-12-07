"""Dell-side Train-only smoke check or formal run for a resident dual-LoRA GRPO server."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import fields
from itertools import islice
from pathlib import Path
from tempfile import mkdtemp

from pydantic import TypeAdapter

from copatch_rl.contracts import ExperimentGroup, RunConfig, TaskSpec
from copatch_rl.execution.grader import GraderExtra, make_container_grader
from copatch_rl.models.project import DeepSeek
from copatch_rl.models.remote_grpo import RemoteGRPOMain, ssh_grpo_command
from copatch_rl.pipelines import (
    HarnessEpisodeRunner,
    _write_json_atomic,
    load_tasks_jsonl,
    make_docker_workspace_factory,
    persist_group_trajectories,
)
from copatch_rl.training.bridge_images import check_d_space, ensure_train_image
from copatch_rl.training.config import TrainingSettings, load_training_settings
from copatch_rl.training.grpo_wire import pack_group, wire_digest
from copatch_rl.training.rollout import RolloutGroup, TrainingAdapter

_LOCAL_GROUP = TypeAdapter(RolloutGroup)  # Full patch/grade evidence stays in the Dell journal.


def select_train(tasks: list[TaskSpec], count: int, seed: int) -> list[TaskSpec]:
    if not 1 <= count <= min(3, len(tasks)) or any(t.split != "train" for t in tasks):
        raise ValueError("This check accepts one to three distinct Train tasks only")
    if len({t.instance_id for t in tasks}) != len(tasks):
        raise ValueError("Duplicate Train IDs")
    return random.Random(seed).sample(sorted(tasks, key=lambda t: t.instance_id), count)


def formal_schedule(train: list[TaskSpec], seed: int) -> list[TaskSpec]:
    if (
        len(train) != 80
        or len({t.instance_id for t in train}) != 80
        or any(t.split != "train" for t in train)
    ):
        raise ValueError("Formal Wave 4 requires exactly 80 distinct Train tasks")
    # Same input order and continuous RNG as run_grpo_pipeline.
    rng = random.Random(seed)
    first, second = list(train), list(train)
    rng.shuffle(first)
    rng.shuffle(second)
    return first + second[:40]


def with_reconnect(
    run: Callable[[], dict], delays: tuple[int, ...] = (5, 15, 30, 60, 120, 180)
) -> dict:
    for delay in delays:
        try:
            return run()
        except ConnectionError as exc:
            print(f"SSH disconnected ({exc}), reconciling checkpoint in {delay}s", file=sys.stderr)
            time.sleep(delay)
    return run()


def train_extras(path: Path, train: list[TaskSpec], selected: list[TaskSpec]) -> dict:
    # Stage 0 writes Train first, in tasks_train order. Never iterate into the next split.
    wanted = {t.instance_id for t in selected}
    extras = {}
    with path.open(encoding="utf-8") as stream:
        for task, line in zip(train, islice(stream, len(train))):
            row = json.loads(line)
            if (row["split"], row["instance_id"], row["base_commit"]) != (
                "train",
                task.instance_id,
                task.base_commit,
            ):
                raise ValueError("Grader asset order/identity differs from the frozen Train list")
            if task.instance_id in wanted:
                extras[task.instance_id] = GraderExtra(
                    **{f.name: row[f.name] for f in fields(GraderExtra) if f.name in row}
                )
                if extras.keys() == wanted:
                    break
    if extras.keys() != wanted or any(not x.test_patch for x in extras.values()):
        raise ValueError("Selected Train tasks are missing their official grading assets")
    return extras


def _append_logs(metrics: Path, trajectories: Path, i: int, group: RolloutGroup, row: dict) -> None:
    persist_group_trajectories(trajectories, group, group_index=i)
    with metrics.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _rebuild_logs(out: Path, count: int) -> None:
    # Only on reconnect. Durable per-group files are authoritative after a torn append.
    metrics, traces = out / "grpo_metrics.tmp", out / "grpo_trajectories.tmp"
    for path in (metrics, traces):
        path.write_text("", encoding="utf-8")
    for i in range(count):
        rec = json.loads((out / f"g{i:04d}.dell.json").read_text())
        row = json.loads((out / f"g{i:04d}.receipt.json").read_text())
        _append_logs(metrics, traces, i, _LOCAL_GROUP.validate_python(rec["group"]), row)
    for path in (metrics, traces):
        path.replace(path.with_suffix(".jsonl"))


def run_groups(
    main: RemoteGRPOMain,
    tasks: Sequence[TaskSpec],
    settings: TrainingSettings,
    sample: Callable[[TaskSpec, int], RolloutGroup],
    out: Path,
    *,
    run_id: str,
    worker: str,
    grade_timeout: int = 900,
    formal: bool = False,
) -> dict:
    """Commit a group on Dell before submitting it. Reconcile a lost GPU reply on reconnect."""
    if not tasks or any(t.split != "train" for t in tasks):
        raise ValueError("Only Train tasks are eligible")
    if formal:
        if len(tasks) != 120 or not main.state.get("formal_120") or run_id == "wave4-bridge-smoke":
            raise ValueError("Formal schedule and GPU must use their own 120-group run")
    elif len(tasks) > 3 or main.state.get("formal_120"):
        raise ValueError("Smoke requires one to three tasks and a smoke server")
    state = main.state
    if state["run_id"] != run_id or state["config_sha256"] != wire_digest(
        settings.model_dump(mode="json")
    ):
        raise ValueError("Dell and GPU run/config identity mismatch")
    identity = {
        "run_id": run_id,
        "worker": worker,
        "grade_timeout": grade_timeout,
        "tasks": [[t.instance_id, t.base_commit, t.difficulty, t.image_tag] for t in tasks],
        **{k: state[k] for k in ("reference_digest", "b3_lora_sha256", "config_sha256")},
    }
    out.mkdir(parents=True, exist_ok=True)
    id_path = out / "run_identity.json"
    if id_path.exists():
        if json.loads(id_path.read_text()) != identity:
            raise ValueError("Dell journal belongs to a different run, task list or policy")
    elif state["cursor"] or state.get("updates_completed", 0) or any(out.iterdir()):
        raise ValueError("Cannot resume without matching Dell run identity")
    else:
        _write_json_atomic(id_path, identity)
    if not 0 <= state["cursor"] <= len(tasks):
        raise ValueError("GPU checkpoint is outside this Train schedule")
    gate = main.zero_step_verify()
    if formal and (
        gate["verified_at_cursor"] != 0
        or (
            state["cursor"] == 0
            and (state["updates_completed"] or gate["weights_digest"] != state["weights_digest"])
        )
    ):
        raise ValueError("Expected verified initial B3 weights at zero updates")
    gate_path = out / "zero_step.json"
    evidence = {
        k: gate[k]
        for k in ("max_abs_logprob_diff", "mean_kl", "reference_digest", "weights_digest")
    }
    if gate_path.exists():
        stored = json.loads(gate_path.read_text())
        if any(stored[k] != v for k, v in evidence.items()):
            raise ValueError("Saved Dell zero-step evidence differs from GPU checkpoint")
    else:
        _write_json_atomic(gate_path, gate)

    resume_at = state["cursor"]
    tags = [t.image_tag for t in tasks]
    if formal:
        print(
            f"Zero gate passed, cursor={resume_at}, updates={state['updates_completed']}",
            flush=True,
        )
    for i, task in enumerate(tasks):
        gid = f"g{i:04d}"
        stage, receipt = out / f"{gid}.dell.json", out / f"{gid}.receipt.json"
        if stage.exists():
            record = json.loads(stage.read_text())
            group = _LOCAL_GROUP.validate_python(record["group"])
        else:
            if main.state["cursor"] != i or receipt.exists():
                raise ValueError("Missing Dell trajectories for a previously submitted group")
            started_at = time.time()
            image = ensure_train_image(tags, i) if formal else None
            start = time.monotonic()
            group = sample(task, i)
            if not group.complete:
                _write_json_atomic(
                    out / f"{gid}.incomplete.json", _LOCAL_GROUP.dump_python(group, mode="json")
                )
                raise RuntimeError(f"{gid} has fewer than four valid Train trajectories; stopped")
            record = {
                "group": _LOCAL_GROUP.dump_python(group, mode="json"),
                "sampling_s": time.monotonic() - start,
                "started_at": started_at,
                "image": image,
            }
            _write_json_atomic(stage, record)
        if group.group_id != gid or any(
            t.episode.instance_id != task.instance_id or t.base_commit != task.base_commit
            for t in group.trajectories
        ):
            raise ValueError("Dell journal group/task mismatch")
        submitted = time.monotonic()
        if receipt.exists():
            if main.state["cursor"] <= i:
                raise ValueError("GPU checkpoint is behind a durable Dell receipt")
            row = json.loads(receipt.read_text())
        elif main.state["cursor"] == i:
            row = main.grpo_step(group, task.difficulty, settings.grpo)
        elif main.state["cursor"] == i + 1:
            # The GPU committed before its SSH reply reached Dell.
            row = main.state["last_result"]
        else:
            raise ValueError("Cannot reconcile Dell receipt with the GPU checkpoint cursor")
        if (
            not row
            or (row["group_index"], row["group_id"], row["instance_id"], row["group_sha256"])
            != (i, gid, task.instance_id, wire_digest(pack_group(group)))
            or row["reference_digest"] != identity["reference_digest"]
        ):
            raise ValueError("GPU receipt is not for the staged Dell group")
        if i + 1 == main.state["cursor"] and (
            any(
                row[k] != main.state[k]
                for k in ("policy_version", "weights_digest", "updates_completed")
            )
            or row["group_sha256"] != main.state["last_result"]["group_sha256"]
        ):
            raise ValueError("Dell receipt and current GPU policy belong to different checkpoints")
        new_receipt = not receipt.exists()
        if new_receipt:
            turns = [v for t in group.trajectories for v in t.episode.turns]
            row = dict(
                row,
                difficulty=task.difficulty,
                image=record.get("image"),
                sampling_s=record["sampling_s"],
                submit_s=time.monotonic() - submitted,
                wall_s=time.time() - record["started_at"] if "started_at" in record else None,
                mean_reward=sum(t.episode.reward for t in group.trajectories) / 4,
                all_invalid_yaml_group=all(not t.yaml_parsed for t in turns),
                all_invalid_dag_group=all(not t.dag_valid for t in turns),
                dag_executable_turn_rate=sum(t.dag_valid for t in turns) / len(turns)
                if turns
                else 0,
                group_elapsed_s=record["sampling_s"] + row["step_elapsed_s"],
            )
            _write_json_atomic(receipt, row)
        if i + 1 == resume_at:
            _rebuild_logs(out, resume_at)
        elif i >= resume_at:
            _append_logs(out / "grpo_metrics.jsonl", out / "grpo_trajectories.jsonl", i, group, row)
        if formal and new_receipt:
            print(
                f"{gid} {task.instance_id} committed, updated={row['updated']}, "
                f"updates={row['updates_completed']}, D free={check_d_space() / 2**30:.2f} GiB",
                flush=True,
            )

    snapshot = main.export_snapshot("final" if formal else "smoke-final")
    result = {
        "run_id": run_id,
        "groups_completed": len(tasks),
        "updates_completed": main.state["updates_completed"],
        "reference_digest": state["reference_digest"],
        "snapshot": snapshot,
        "train_ids": [t.instance_id for t in tasks],
    }
    _write_json_atomic(out / "bridge_report.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tasks", type=Path, default=Path("grader_assets/tasks_train.jsonl"))
    parser.add_argument(
        "--grader-extras", type=Path, default=Path("grader_assets/test_patches.jsonl")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--groups", type=int, choices=(1, 2, 3), default=3)
    mode.add_argument(
        "--formal-120",
        action="store_true",
        help="80+40 Train groups, image rotation and shutdown after final export",
    )
    parser.add_argument(
        "--plan", action="store_true", help="List Train tasks/images without connecting"
    )
    parser.add_argument("--host", default="copatch-gpu")
    parser.add_argument("--remote-repo", default="/root/autodl-tmp/copatch-rl/repo")
    parser.add_argument("--base-model", default="/root/autodl-tmp/copatch-rl/models/Qwen3-1.7B")
    parser.add_argument("--b3-lora", help="GPU directory of the sealed, unmerged B3 adapter")
    parser.add_argument(
        "--expected-b3-sha256", help="Trusted SHA-256 of the sealed adapter_model.safetensors"
    )
    parser.add_argument("--remote-config", default="configs/training.toml")
    parser.add_argument(
        "--remote-run-dir", default="/root/autodl-tmp/copatch-rl/wave4-bridge-smoke"
    )
    parser.add_argument("--run-id", default="wave4-bridge-smoke")
    parser.add_argument(
        "--forced-command", help="Fixed command explicitly allowed by the restricted Dell key"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/wave4-bridge-smoke"))
    parser.add_argument("--repo-cache-dir", type=Path, default=Path("workspaces/repo_cache"))
    parser.add_argument(
        "--workspaces-dir", type=Path, default=Path("workspaces/wave4-bridge-smoke")
    )
    parser.add_argument("--pull-if-missing", action="store_true")
    args = parser.parse_args(argv)
    settings = load_training_settings(args.config)
    train = load_tasks_jsonl(args.train_tasks)
    if args.formal_120:
        tasks = formal_schedule(train, settings.model.init_seed)
    else:
        tasks = select_train(train, args.groups, settings.model.init_seed)
    if args.plan:
        print(json.dumps([(t.instance_id, t.image_tag) for t in tasks], indent=2))
        return
    if not (args.forced_command or args.b3_lora) or not args.expected_b3_sha256:
        parser.error("Supply --b3-lora or --forced-command, and --expected-b3-sha256")
    if (
        settings.model.dtype != "bfloat16"
        or settings.grpo.temperature != 1
        or settings.harness.sub_temperature != 0
    ):
        parser.error("GPU smoke requires BF16, Main T=1 and worker T=0")
    if args.formal_120 and (
        not args.forced_command
        or args.run_id == "wave4-bridge-smoke"
        or args.output_dir.resolve() == Path("artifacts/wave4-bridge-smoke").resolve()
        or args.workspaces_dir.resolve() == Path("workspaces/wave4-bridge-smoke").resolve()
    ):
        parser.error("Formal runs need a dedicated forced command, run ID, output and workspace")
    extras = train_extras(args.grader_extras, train, tasks)
    grade = make_container_grader({t.instance_id: t for t in tasks}, extras, timeout_s=900)
    worker = DeepSeek(json_output=True)
    if worker.name != "deepseek-flash":
        parser.error("Expected the frozen deepseek-flash worker")
    command = ssh_grpo_command(
        args.host,
        repo=args.remote_repo,
        base_model=args.base_model,
        b3_lora=args.b3_lora or "",
        config=args.remote_config,
        run_dir=args.remote_run_dir,
        run_id=args.run_id,
        forced_command=args.forced_command,
    )

    def run(remote: RemoteGRPOMain) -> dict:
        if (
            remote.state["b3_lora_sha256"] != args.expected_b3_sha256
            or remote.state["device"] != "cuda"
            or remote.state["dtype"] != "bfloat16"
        ):
            raise RuntimeError("Unexpected B3 adapter SHA-256, device or dtype")

        def sample(task: TaskSpec, i: int) -> RolloutGroup:
            gid = f"g{i:04d}"
            seed = settings.model.init_seed + i
            rng = random.Random(seed)
            runners = []
            # A crash mid-group must not reuse an unfinished candidate's checkout.
            args.workspaces_dir.mkdir(parents=True, exist_ok=True)
            workspace = make_docker_workspace_factory(
                repo_cache_dir=args.repo_cache_dir,
                workspaces_dir=Path(mkdtemp(prefix=f"{gid}-", dir=args.workspaces_dir)),
                pull_if_missing=args.pull_if_missing,
            )

            def runner(*_):
                if args.formal_120:
                    check_d_space()
                r = HarnessEpisodeRunner(
                    workspace_factory=workspace,
                    sub_model=worker,
                    main_model=remote,
                    run_id=args.run_id,
                    harness=settings.harness,
                    grpo_generator=rng,
                )
                runners.append(r)
                return r

            group = TrainingAdapter(runner, grade).sample_group(
                task,
                RunConfig(
                    experiment_group=ExperimentGroup.B4,
                    mode="hybrid",
                    policy_version=remote.name,
                    seed=seed,
                ),
                group_id=gid,
                group_size=4,
                max_infra_retries=settings.grpo.max_infra_retries,
            )
            for r in runners:
                r.reclaim_settled(group)
            return group

        report = run_groups(
            remote,
            tasks,
            settings,
            sample,
            args.output_dir,
            run_id=args.run_id,
            worker=worker.name,
            formal=args.formal_120,
        )
        if args.formal_120:
            ack = remote.finish_and_shutdown()
            _write_json_atomic(args.output_dir / "shutdown.json", ack)
        return report

    def connect() -> dict:
        with RemoteGRPOMain(command) as remote:
            return run(remote)

    report = with_reconnect(connect) if args.formal_120 else connect()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
