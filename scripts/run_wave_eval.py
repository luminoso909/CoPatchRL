"""Run Waves 1/3/5 batch evaluation (B0-B4, Dev, sealed Held-out, teacher SFT, API transfer)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from copatch_rl.contracts import ExperimentGroup, RunConfig
from copatch_rl.execution.grader import load_grader_extras, make_container_grader
from copatch_rl.models.project import CompatibleAPI, DeepSeek, LocalQwen, VLLMClient
from copatch_rl.pipelines import (
    load_tasks_jsonl,
    make_docker_workspace_factory,
    run_batch_evaluation,
)
from copatch_rl.training.config import load_training_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch evaluate a Stage 0 split or subset.")
    parser.add_argument("--tasks", type=Path, required=True, help="Host-only TaskSpec JSONL.")
    parser.add_argument(
        "--grader-extras",
        type=Path,
        default=Path("grader_assets/test_patches.jsonl"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/training.toml"))
    parser.add_argument("--group", choices=[g.value for g in ExperimentGroup], required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-cache-dir", type=Path, default=Path("workspaces/repo_cache"))
    parser.add_argument("--workspaces-dir", type=Path, default=Path("workspaces/eval"))
    parser.add_argument("--sub", choices=["vllm", "deepseek", "api"], default="vllm")
    parser.add_argument(
        "--vllm-url",
        default=os.getenv("COPATCH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument("--sub-model", default=os.getenv("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ"))
    parser.add_argument(
        "--main-backend",
        choices=["none", "local", "deepseek", "api"],
        default="none",
        help="Main orchestrator backend ('local' for 1.7B, 'deepseek'/'api' for Wave 1 teacher).",
    )
    parser.add_argument("--main-model", type=Path, help="Local Main base/merged model path.")
    parser.add_argument("--adapter", type=Path, help="Optional unmerged LoRA adapter path.")
    parser.add_argument(
        "--disable-adapter",
        action="store_true",
        help="Keep unmerged adapter disabled (Wave 3 B2 hot-toggle on b3_sft_lora).",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Seal heldout results (suppress metric printout until Stage 6 unseal).",
    )
    parser.add_argument(
        "--extract-sft",
        type=Path,
        help="Optional output JSONL for Wave 1 real_run SFTSample extraction.",
    )
    parser.add_argument("--pull-if-missing", action="store_true")
    parser.add_argument("--grade-timeout", type=int, default=300)
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Keep settled repo/base_repo trees on disk instead of reclaiming after receipt.",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks_jsonl(args.tasks)
    extras = load_grader_extras(args.grader_extras)
    settings = load_training_settings(args.config)
    group = ExperimentGroup(args.group)

    if args.sub == "vllm":
        sub_model = VLLMClient(base_url=args.vllm_url, model=args.sub_model)
    elif args.sub == "deepseek":
        sub_model = DeepSeek()
    else:
        sub_model = CompatibleAPI.from_env()

    main_model = None
    if group not in (ExperimentGroup.B0, ExperimentGroup.B1):
        if args.main_backend == "local":
            if args.main_model is None:
                raise SystemExit("--main-model is required when --main-backend=local")
            local_main = LocalQwen(args.main_model, args.device, adapter_path=args.adapter)
            if args.disable_adapter and args.adapter is not None:
                local_main.set_adapter_enabled(False)
            main_model = local_main
        elif args.main_backend == "deepseek":
            main_model = DeepSeek()
        elif args.main_backend == "api":
            main_model = CompatibleAPI.from_env()
        else:
            raise SystemExit(f"Group {group.value} requires --main-backend local|deepseek|api")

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
    run_cfg = RunConfig(
        experiment_group=group,
        mode="hybrid" if args.sub in ("deepseek", "api") else "local",
        policy_version=args.policy_version,
        seed=args.seed,
    )
    try:
        report = run_batch_evaluation(
            tasks,
            config=run_cfg,
            workspace_factory=ws_factory,
            sub_model=sub_model,
            main_model=main_model,
            grade=grader,
            output_dir=args.output_dir,
            harness=settings.harness,
            resume=not args.no_resume,
            seal_results=args.seal,
            extract_sft_path=args.extract_sft,
            reclaim_workspaces=not args.keep_workspaces,
        )
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from None
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
