"""Check frozen Dev assets on the Docker host, or run selected Stage 3 baselines."""

import argparse
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

from copatch_rl.cli import add_sub_arguments, load_sub_backend, worker_output_dir
from copatch_rl.contracts import ExperimentGroup, RunConfig
from copatch_rl.execution.grader import load_grader_extras, make_container_grader
from copatch_rl.manifest import FrozenManifest
from copatch_rl.models.ssh_main import SSHMain
from copatch_rl.pipelines import (
    load_tasks_jsonl,
    make_docker_workspace_factory,
    run_batch_evaluation,
)
from copatch_rl.training.config import load_training_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", choices=["b0", "b1", "b2"], help="Default: check only")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--available", action="store_true", help="Use only installed Dev images")
    batch.add_argument(
        "--instance-id", action="append", help="Repeat to select a local image batch"
    )
    parser.add_argument("--host", default="copatch-gpu")
    parser.add_argument("--remote-root", default=os.getenv("COPATCH_REMOTE_ROOT"))
    add_sub_arguments(parser, vllm_port=18000)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.output_dir = args.output_dir or worker_output_dir("artifacts/stage3", args.sub)
    os.umask(0o077)

    tasks = load_tasks_jsonl(Path("grader_assets/tasks_dev.jsonl"))
    manifest = FrozenManifest.model_validate_json(
        Path("manifests/stage0_manifest.json").read_bytes()
    )
    frozen = {
        (t.instance_id, t.base_commit, t.image_tag) for t in manifest.entries if t.split == "dev"
    }
    actual = {(t.instance_id, t.base_commit, t.image_tag) for t in tasks if t.split == "dev"}
    if len(tasks) != 20 or len(frozen) != 20 or actual != frozen:
        parser.error("Expected the complete frozen 20-task Dev split")
    by_id = {t.instance_id: t for t in tasks}
    extras = load_grader_extras(Path("grader_assets/test_patches.jsonl"))
    if any(k not in extras or not extras[k].test_patch for k in by_id):
        parser.error("Missing Dev grading material")
    selected = list(dict.fromkeys(args.instance_id or by_id))
    if not by_id.keys() >= set(selected):
        parser.error("Unknown Dev instance")
    settings = load_training_settings(Path("configs/training.toml"))
    images = subprocess.check_output(
        ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], text=True
    ).splitlines()
    if args.available:
        selected = [k for k in selected if by_id[k].image_tag in images]
        print(f"Installed batch ({len(selected)}/20):", *selected)
        if not selected:
            raise SystemExit("No Dev images installed")
    missing = [by_id[k].image_tag for k in selected if by_id[k].image_tag not in images]
    print(
        f"Frozen Dev and grading assets OK. Images {len(selected) - len(missing)}/{len(selected)}"
    )
    if missing:
        raise SystemExit("Missing images:\n" + "\n".join(missing))
    if not args.run:
        return
    if "b2" in args.run and not args.remote_root:
        parser.error("B2 requires --remote-root or COPATCH_REMOTE_ROOT")

    sub = load_sub_backend(args)
    if args.sub == "vllm":
        sub.count_tokens("Ready", "Check")  # Fail early if the SSH tunnel is down.
    grade = make_container_grader(by_id, extras, timeout_s=300)
    factory = make_docker_workspace_factory(
        repo_cache_dir=Path("workspaces/repo_cache"),
        workspaces_dir=args.output_dir / "workspaces",
    )
    for group in args.run:
        remote = SSHMain(args.host, args.remote_root) if group == "b2" else nullcontext(None)
        with remote as model:
            for key in selected if len(selected) < len(tasks) else [None]:
                report = run_batch_evaluation(
                    tasks,
                    only_instance_id=key,
                    config=RunConfig(
                        experiment_group=ExperimentGroup(group),
                        mode="local" if args.sub == "vllm" else "hybrid",
                        policy_version="stage3-dev",
                        seed=42,
                    ),
                    workspace_factory=factory,
                    sub_model=sub,
                    main_model=model,
                    main_weights_sha256=model.weights_sha256 if model else None,
                    grade=grade,
                    output_dir=args.output_dir / group,
                    harness=settings.harness,
                )
            print(group, report["completed"], "/", report["total"], report["summary"], flush=True)
            failed = [
                e for e in report["summary"]["ungraded_tasks"] if e["instance_id"] in selected
            ]
            if failed:
                raise SystemExit(f"Unsettled tasks, rerun after checking logs: {failed}")


if __name__ == "__main__":
    main()
