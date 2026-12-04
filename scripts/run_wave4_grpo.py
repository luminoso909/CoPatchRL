"""Run Wave 4: B4 multi-turn GRPO from sealed b3_merged/ with Dev monitoring and resume."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from copatch_rl.contracts import ExperimentGroup
from copatch_rl.execution.grader import load_grader_extras, make_container_grader
from copatch_rl.manifest import FrozenManifest
from copatch_rl.models.project import VLLMClient
from copatch_rl.pipelines import (
    load_tasks_jsonl,
    make_docker_workspace_factory,
    run_grpo_pipeline,
    task_list_sha256,
)
from copatch_rl.training.config import load_training_settings
from copatch_rl.training.grpo_adapter import parse_dev_checkpoint_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 4: Serial GRPO from b3_merged/.")
    parser.add_argument("--train-tasks", type=Path, default=Path("grader_assets/tasks_train.jsonl"))
    parser.add_argument("--dev-tasks", type=Path, default=Path("grader_assets/tasks_dev.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/stage0_manifest.json"))
    parser.add_argument(
        "--grader-extras",
        type=Path,
        default=Path("grader_assets/test_patches.jsonl"),
    )
    parser.add_argument("--b3-merged", type=Path, required=True, help="Sealed Wave 2 b3_merged/.")
    parser.add_argument(
        "--b3-dev-summary",
        type=Path,
        required=True,
        help="Wave 3 B3 Dev summary.json used as selection reference.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/wave4_b4_grpo"))
    parser.add_argument("--repo-cache-dir", type=Path, default=Path("workspaces/repo_cache"))
    parser.add_argument("--workspaces-dir", type=Path, default=Path("workspaces/grpo"))
    parser.add_argument(
        "--vllm-url",
        default=os.getenv("COPATCH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument("--sub-model", default=os.getenv("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--pull-if-missing", action="store_true")
    parser.add_argument("--grade-timeout", type=int, default=300)
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Keep settled repo/base_repo trees on disk instead of reclaiming after group step.",
    )
    args = parser.parse_args(argv)

    settings = load_training_settings(args.config)
    train_tasks = load_tasks_jsonl(args.train_tasks)
    dev_tasks = load_tasks_jsonl(args.dev_tasks)
    manifest = FrozenManifest.model_validate_json(args.manifest.read_bytes())
    frozen_dev = {
        (t.instance_id, t.base_commit, t.split) for t in manifest.entries if t.split == "dev"
    }
    supplied_dev = {(t.instance_id, t.base_commit, t.split) for t in dev_tasks}
    if supplied_dev != frozen_dev or len(dev_tasks) != len(frozen_dev):
        raise SystemExit("--dev-tasks must match the complete Dev split in the frozen manifest")
    extras = load_grader_extras(args.grader_extras)

    b3_raw = json.loads(args.b3_dev_summary.read_text(encoding="utf-8"))
    try:
        b3_metrics = parse_dev_checkpoint_metrics(
            b3_raw,
            expected_group=ExperimentGroup.B3,
            expected_task_ids_sha256=task_list_sha256(dev_tasks),
            expected_total_tasks=len(dev_tasks),
            checkpoint_id="b3",
            updates_completed=0,
            require_full_coverage=True,
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid B3 Dev summary ({args.b3_dev_summary}): {exc}") from None

    all_tasks = {t.instance_id: t for t in [*train_tasks, *dev_tasks]}
    grader = make_container_grader(all_tasks, extras, timeout_s=args.grade_timeout)
    ws_factory = make_docker_workspace_factory(
        repo_cache_dir=args.repo_cache_dir,
        workspaces_dir=args.workspaces_dir,
        pull_if_missing=args.pull_if_missing,
    )
    sub_model = VLLMClient(base_url=args.vllm_url, model=args.sub_model)

    report = run_grpo_pipeline(
        train_tasks,
        dev_tasks,
        b3_merged_path=args.b3_merged,
        b3_dev_metrics=b3_metrics,
        settings=settings,
        workspace_factory=ws_factory,
        sub_model=sub_model,
        grade=grader,
        output_dir=args.output_dir,
        epochs=args.epochs,
        max_groups=args.max_groups,
        device=args.device,
        resume=not args.no_resume,
        reclaim_workspaces=not args.keep_workspaces,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
