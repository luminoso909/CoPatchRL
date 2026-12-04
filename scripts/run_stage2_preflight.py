"""Run Stage 2 mandatory 3-item preflight (calibration, 6-task B0, temp-LoRA G=4 check)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from copatch_rl.execution.grader import load_grader_extras, make_container_grader
from copatch_rl.models.project import CompatibleAPI, DeepSeek, VLLMClient
from copatch_rl.pipelines import (
    load_tasks_jsonl,
    make_docker_workspace_factory,
    run_stage2_preflight,
)
from copatch_rl.training.config import load_training_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 lightweight 6-task preflight.")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("grader_assets/tasks_smoke_6.jsonl"),
        help="Host-only TaskSpec JSONL for smoke_6.",
    )
    parser.add_argument(
        "--grader-extras",
        type=Path,
        default=Path("grader_assets/test_patches.jsonl"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    parser.add_argument("--base-model", type=Path, required=True, help="Local Qwen3-1.7B path.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/stage2_preflight"))
    parser.add_argument("--repo-cache-dir", type=Path, default=Path("workspaces/repo_cache"))
    parser.add_argument("--workspaces-dir", type=Path, default=Path("workspaces/stage2"))
    parser.add_argument("--sub", choices=["vllm", "deepseek", "api"], default="vllm")
    parser.add_argument(
        "--vllm-url",
        default=os.getenv("COPATCH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument("--sub-model", default=os.getenv("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--pull-if-missing", action="store_true")
    parser.add_argument("--grade-timeout", type=int, default=300)
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Keep settled repo/base_repo trees on disk instead of reclaiming.",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks_jsonl(args.tasks)
    extras = load_grader_extras(args.grader_extras)
    settings = load_training_settings(args.config)

    if args.sub == "vllm":
        sub_model = VLLMClient(base_url=args.vllm_url, model=args.sub_model)
    elif args.sub == "deepseek":
        sub_model = DeepSeek()
    else:
        sub_model = CompatibleAPI.from_env()

    ws_factory = make_docker_workspace_factory(
        repo_cache_dir=args.repo_cache_dir,
        workspaces_dir=args.workspaces_dir,
        pull_if_missing=args.pull_if_missing,
    )
    grader = make_container_grader(
        {t.instance_id: t for t in tasks},
        extras,
        timeout_s=args.grade_timeout,
    )
    report = run_stage2_preflight(
        tasks,
        workspace_factory=ws_factory,
        sub_model=sub_model,
        grade=grader,
        base_model_path=args.base_model,
        settings=settings,
        output_dir=args.output_dir,
        device=args.device,
        reclaim_workspaces=not args.keep_workspaces,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_engineering_checks_passed"]:
        reasons = report.get("failure_reasons", [])
        if isinstance(reasons, list) and reasons:
            print("Stage 2 preflight failed:", file=sys.stderr)
            for reason in reasons:
                print(f"  - {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
