"""Command-line entry point for CoPatch-RL v3 runs, SFT filtering, and evaluation summaries."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path

from copatch_rl.agent import Model, run_episode
from copatch_rl.contracts import (
    DIFFICULTY_NODE_CAP,
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    RunConfig,
    SFTSample,
    TaskSpec,
    TesterStatus,
)
from copatch_rl.execution.project import RepoWorkspace, verify_docker_image_available
from copatch_rl.manifest import (
    DEFAULT_SWE_GYM_REPOS,
    DatasetSourceRecord,
    FrozenManifest,
    build_stage0_manifest,
    materialize_from_manifest,
    read_jsonl,
    verify_frozen_manifest,
    verify_public_jsonl_no_leakage,
    write_prepared_artifacts,
)
from copatch_rl.models.project import CompatibleAPI, DeepSeek, LocalQwen, VLLMClient
from copatch_rl.training.config import HarnessSettings
from copatch_rl.training.sft import filter_sft_samples


def summarize_episodes(
    episodes: Sequence[EpisodeRecord],
    *,
    expected_task_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Compute v3 core metrics with explicit fixed-tasklist denominator and grade coverage."""
    by_id = {ep.instance_id: ep for ep in episodes}
    episodes = list(by_id.values())  # The last attempt is the current result for each task.
    total = len(episodes)
    fixed_total = len(expected_task_ids) if expected_task_ids is not None else total
    if total == 0 and fixed_total == 0:
        return {
            "episodes_total": 0,
            "total_tasks": 0,
            "graded_count": 0,
            "candidate_error_count": 0,
            "valid_grade_coverage": 0.0,
            "resolved_count": 0,
            "resolved_rate_over_total": 0.0,
            "resolved_rate_over_graded": 0.0,
            "resolved_rate": 0.0,
            "mean_f2p_rate": 0.0,
            "mean_f2p_rate_over_total": 0.0,
            "ungraded_tasks": [],
        }

    graded = [ep for ep in episodes if ep.grade and ep.grade.scored]
    ungraded_tasks: list[dict[str, str]] = []
    if expected_task_ids is not None:
        for iid in expected_task_ids:
            ep = by_id.get(iid)
            if ep is None:
                ungraded_tasks.append({"instance_id": iid, "reason": "missing_episode"})
            elif ep.grade is None:
                ungraded_tasks.append({"instance_id": iid, "reason": ep.ended_by.value})
            elif not ep.grade.scored:
                ungraded_tasks.append(
                    {
                        "instance_id": iid,
                        "reason": ep.grade.error_detail or ep.grade.status,
                    }
                )
    else:
        for ep in episodes:
            if ep.grade is None:
                ungraded_tasks.append({"instance_id": ep.instance_id, "reason": ep.ended_by.value})
            elif not ep.grade.scored:
                ungraded_tasks.append(
                    {
                        "instance_id": ep.instance_id,
                        "reason": ep.grade.error_detail or ep.grade.status,
                    }
                )

    delivery_faults = sum(
        1
        for ep in episodes
        if ep.ended_by == ErrorCode.DELIVERY_FAULT
        or (ep.grade is not None and ep.grade.status == "DELIVERY_FAULT")
    )
    infra_errors = sum(
        1
        for ep in episodes
        if ep.ended_by == ErrorCode.INFRA_ERROR
        or (ep.grade is not None and ep.grade.status == "INFRA_ERROR")
    )

    resolved_count = sum(1 for ep in graded if ep.grade is not None and ep.grade.resolved)
    f2p_rates = [
        0.0 if ep.grade.status != "GRADED" else (ep.grade.f2p_passed / ep.grade.f2p_total)  # type: ignore[operator]
        for ep in graded
        if ep.grade is not None
    ]
    no_reg_count = sum(1 for ep in graded if ep.grade is not None and ep.grade.no_regression_tests)
    public_green_episodes = [
        ep
        for ep in graded
        if any(turn.tester_status == TesterStatus.REPRO_VERIFIED_PASS for turn in ep.turns)
    ]
    false_green_count = sum(1 for ep in graded if ep.public_pass_official_fail)

    all_turns = [turn for ep in episodes for turn in ep.turns]
    turn_count = len(all_turns)
    yaml_parsed_turns = sum(1 for turn in all_turns if turn.yaml_parsed)
    dag_valid_turns = sum(1 for turn in all_turns if turn.dag_valid)
    valid_turns = [turn for turn in all_turns if turn.dag_valid]

    yaml_parsed_eps = sum(1 for ep in episodes if ep.turns and all(t.yaml_parsed for t in ep.turns))
    dag_valid_eps = sum(1 for ep in episodes if ep.turns and all(t.dag_valid for t in ep.turns))

    cap_turn_total = 0
    cap_turn_ok = 0
    cap_ep_total = 0
    cap_ep_ok = 0
    s_complex_vals: list[float] = []
    by_difficulty: dict[str, dict[str, int | float]] = {}

    for ep in episodes:
        if ep.reward_breakdown is None:
            continue
        diff = ep.reward_breakdown.difficulty
        n_max = DIFFICULTY_NODE_CAP[diff]
        bucket = by_difficulty.setdefault(
            diff.value,
            {"episodes": 0, "resolved": 0, "valid_turns": 0, "nodes_sum": 0},
        )
        bucket["episodes"] += 1
        if ep.reward_breakdown.resolved:
            bucket["resolved"] += 1

        ep_valid_turns = [t for t in ep.turns if t.dag_valid]
        cap_ep_total += 1
        if ep.turns and all(t.dag_valid and t.num_nodes <= n_max for t in ep.turns):
            cap_ep_ok += 1
        for turn in ep_valid_turns:
            cap_turn_total += 1
            bucket["valid_turns"] += 1
            bucket["nodes_sum"] += turn.num_nodes
            if turn.num_nodes <= n_max:
                cap_turn_ok += 1
        for sc in ep.reward_breakdown.per_turn_s_complex:
            if sc is not None:
                s_complex_vals.append(sc)

    stratified = {
        diff: {
            "episodes": stats["episodes"],
            "resolved": stats["resolved"],
            "resolved_rate": stats["resolved"] / stats["episodes"] if stats["episodes"] else 0.0,
            "mean_nodes_per_valid_turn": (
                stats["nodes_sum"] / stats["valid_turns"] if stats["valid_turns"] else 0.0
            ),
        }
        for diff, stats in sorted(by_difficulty.items())
    }

    denom_total = fixed_total if fixed_total > 0 else 1
    resolved_over_graded = resolved_count / len(graded) if graded else 0.0
    resolved_over_total = resolved_count / fixed_total if fixed_total else 0.0
    mean_f2p_graded = sum(f2p_rates) / len(f2p_rates) if f2p_rates else 0.0
    mean_f2p_total = sum(f2p_rates) / fixed_total if fixed_total else 0.0
    valid_coverage = len(graded) / fixed_total if fixed_total else 0.0

    return {
        "episodes_total": total,
        "total_tasks": fixed_total,
        "graded_count": len(graded),
        "candidate_error_count": sum(
            1 for ep in graded if ep.grade and ep.grade.status == "CANDIDATE_ERROR"
        ),
        "valid_grade_coverage": valid_coverage,
        "delivery_fault_count": delivery_faults,
        "infra_error_count": infra_errors,
        "ungraded_tasks": ungraded_tasks,
        "resolved_count": resolved_count,
        "resolved_rate_over_total": resolved_over_total,
        "resolved_rate_over_graded": resolved_over_graded,
        "resolved_rate": resolved_over_graded,
        "mean_f2p_rate": mean_f2p_graded,
        "mean_f2p_rate_over_total": mean_f2p_total,
        "no_regression_tests_rate": no_reg_count / len(graded) if graded else 0.0,
        "public_green_count": len(public_green_episodes),
        "public_pass_official_fail_count": false_green_count,
        "public_pass_official_fail_rate": (
            false_green_count / len(public_green_episodes) if public_green_episodes else 0.0
        ),
        "yaml_parseable_turn_rate": yaml_parsed_turns / turn_count if turn_count else 0.0,
        "yaml_parseable_episode_rate": yaml_parsed_eps / total if total else 0.0,
        "dag_executable_turn_rate": dag_valid_turns / turn_count if turn_count else 0.0,
        "dag_executable_episode_rate": dag_valid_eps / total if total else 0.0,
        "node_cap_compliant_turn_rate": (cap_turn_ok / cap_turn_total if cap_turn_total else None),
        "node_cap_compliant_episode_rate": cap_ep_ok / cap_ep_total if cap_ep_total else None,
        "mean_nodes_per_valid_turn": (
            sum(t.num_nodes for t in valid_turns) / len(valid_turns) if valid_turns else 0.0
        ),
        "mean_s_complex": (sum(s_complex_vals) / len(s_complex_vals) if s_complex_vals else None),
        "mean_prompt_tokens": sum(ep.prompt_tokens for ep in episodes) / total if total else 0.0,
        "mean_completion_tokens": (
            sum(ep.completion_tokens for ep in episodes) / total if total else 0.0
        ),
        "mean_total_tokens": (
            sum(ep.prompt_tokens + ep.completion_tokens for ep in episodes) / total
            if total
            else 0.0
        ),
        "mean_elapsed_s": sum(ep.elapsed_s for ep in episodes) / denom_total if total else 0.0,
        "by_difficulty": stratified,
    }


def add_sub_arguments(
    parser: argparse.ArgumentParser, *, local: bool = False, vllm_port: int = 8000
) -> None:
    choices = ["deepseek", "vllm", "api"]
    if local:
        choices.append("local")
    parser.add_argument(
        "--sub",
        choices=choices,
        default="deepseek",
        help="Frozen worker (default: DeepSeek via DEEPSEEK_MODEL and DEEPSEEK_API_KEY).",
    )
    parser.set_defaults(vllm_port=vllm_port)
    parser.add_argument("--vllm-url", help="Local endpoint for --sub vllm.")
    parser.add_argument("--sub-model", help="Model for --sub vllm or --sub local.")


def load_sub_backend(args: argparse.Namespace) -> Model:
    if args.sub in ("deepseek", "api"):
        if args.vllm_url or args.sub_model:
            raise ValueError("For local vLLM options, specify --sub vllm explicitly.")
        return DeepSeek(json_output=True) if args.sub == "deepseek" else CompatibleAPI.from_env()
    model = args.sub_model or os.getenv("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ")
    if args.sub == "vllm":
        url = args.vllm_url or os.getenv(
            "COPATCH_VLLM_BASE_URL", f"http://127.0.0.1:{args.vllm_port}/v1"
        )
        return VLLMClient(base_url=url, model=model)
    return LocalQwen(args.data_dir.expanduser() / model, args.device)


def worker_output_dir(base: str, backend: str) -> Path:
    """Keep the original vLLM run directories available for explicit local resumes."""
    return Path(base if backend == "vllm" else f"{base}-{backend}")


def _cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    issue = args.issue if args.issue is not None else args.issue_file.read_text(encoding="utf-8")
    if not issue.strip():
        parser.error("A nonempty issue statement is required.")
    if min(args.max_turns, args.total_tokens, args.timeout) < 1:
        parser.error("Budgets and timeouts must be positive.")

    group = ExperimentGroup(args.group)
    verify_docker_image_available(args.image)

    if args.work_root:
        args.work_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="copatch-run-", dir=args.work_root)).resolve()
    print(f"Run directory: {root}", flush=True)

    workspace = RepoWorkspace(
        root,
        args.repo,
        args.base_commit,
        image_tag=args.image,
        use_docker=True,
    )
    sub = load_sub_backend(args)
    main_model: Model | None = None
    if group not in (ExperimentGroup.B0, ExperimentGroup.B1):
        data = args.data_dir.expanduser()
        model_path = args.main_model if args.main_model is not None else (data / "Qwen3-1.7B")
        main_model = LocalQwen(model_path, args.device, adapter_path=args.adapter)
        if group == ExperimentGroup.B2 and args.adapter is not None:
            main_model.set_adapter_enabled(False)

    task = TaskSpec(
        instance_id=args.instance_id or f"local-{args.repo.name}",
        repo=args.repo.name,
        base_commit=workspace.base_commit,
        problem_statement=issue,
        split="smoke",
        source="local_fixture",
        image_tag=args.image,
        difficulty=Difficulty(args.difficulty),
        difficulty_basis="fixture",
    )
    config = RunConfig(
        experiment_group=group,
        mode="hybrid" if args.sub in ("deepseek", "api") else "local",
        policy_version=f"{group.value}-cli",
        seed=args.seed,
    )
    harness = HarnessSettings(
        max_turns=args.max_turns,
        task_token_budget=args.total_tokens,
        task_timeout_s=args.timeout,
    )
    reg_cmd = shlex.split(args.regression_cmd) if args.regression_cmd else None
    result = run_episode(
        task,
        config,
        workspace,
        sub_model=sub,
        main_model=main_model,
        episode_id=f"ep-{uuid.uuid4().hex[:8]}",
        run_id=root.name,
        harness=harness,
        default_regression_cmd=reg_cmd,
    )
    ep = result.episode
    (root / "episode.json").write_text(ep.model_dump_json(indent=2), encoding="utf-8")
    if ep.patch is not None:
        (root / "candidate.patch").write_text(ep.patch.patch_text, encoding="utf-8")
    print(
        f"Ended: {ep.ended_by.value} | Turns: {len(ep.turns)} | "
        f"Verified patch: {bool(ep.patch and ep.patch.apply_verified)} | "
        f"Tokens: {ep.prompt_tokens + ep.completion_tokens}",
        flush=True,
    )
    if ep.ended_by == ErrorCode.DELIVERY_FAULT:
        return 2
    return 0 if ep.ended_by == ErrorCode.EARLY_STOPPED else 1


def _cmd_filter_sft(args: argparse.Namespace) -> int:
    samples = [
        SFTSample.model_validate_json(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = filter_sft_samples(samples, audit_ratio=args.audit_ratio, audit_seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in report.kept:
            print(item.model_dump_json(), file=handle)
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("w", encoding="utf-8") as handle:
            for item in report.audit_sample:
                print(item.model_dump_json(), file=handle)
    summary = {
        "input_total": len(samples),
        "kept_total": len(report.kept),
        "real_run_count": report.real_run_count,
        "synthetic_count": report.synthetic_count,
        "audit_sample_count": len(report.audit_sample),
        "rejected_by_stage": report.rejected_by_stage,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    episodes = [
        EpisodeRecord.model_validate_json(line)
        for line in args.episodes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(json.dumps(summarize_episodes(episodes), ensure_ascii=False, indent=2))
    return 0


def _cmd_build_manifest(args: argparse.Namespace) -> int:
    raw_dir: Path = args.raw_dir
    sources_raw = json.loads((raw_dir / "sources.json").read_text(encoding="utf-8"))
    sources = [DatasetSourceRecord.model_validate(item) for item in sources_raw]
    repos = tuple(args.repos) if args.repos else DEFAULT_SWE_GYM_REPOS
    manifest, public_tasks, grader_tasks, grader_extras = build_stage0_manifest(
        swe_gym_rows=read_jsonl(raw_dir / "swe_gym.jsonl"),
        swe_gym_lite_rows=read_jsonl(raw_dir / "swe_gym_lite.jsonl"),
        swe_bench_verified_rows=read_jsonl(raw_dir / "swe_bench_verified.jsonl"),
        sources=sources,
        selected_swe_gym_repos=repos,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    digests = write_prepared_artifacts(
        manifest,
        public_tasks,
        grader_tasks,
        grader_extras,
        prepared_dir=args.prepared_dir,
        grader_dir=args.grader_dir,
    )
    summary = verify_frozen_manifest(manifest)
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "summary": summary,
                "prepared_digests": digests,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_materialize_manifest(args: argparse.Namespace) -> int:
    manifest = FrozenManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    raw_dir: Path = args.raw_dir
    public_tasks, grader_tasks, grader_extras = materialize_from_manifest(
        manifest,
        swe_gym_rows=read_jsonl(raw_dir / "swe_gym.jsonl"),
        swe_bench_verified_rows=read_jsonl(raw_dir / "swe_bench_verified.jsonl"),
    )
    digests = write_prepared_artifacts(
        manifest,
        public_tasks,
        grader_tasks,
        grader_extras,
        prepared_dir=args.prepared_dir,
        grader_dir=args.grader_dir,
    )
    print(json.dumps({"materialized": len(public_tasks), "digests": digests}, indent=2))
    return 0


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    manifest = FrozenManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    summary = verify_frozen_manifest(manifest)
    public_checked: dict[str, int] = {}
    if args.prepared_dir is not None:
        for path in sorted(args.prepared_dir.glob("public_*.jsonl")):
            public_checked[path.name] = verify_public_jsonl_no_leakage(path)
    out: dict[str, object] = {"summary": summary}
    if public_checked:
        out["public_jsonl_verified"] = public_checked
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="copatch",
        description="CoPatch-RL v3: Dynamic layered-DAG multi-agent patch generation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run one repository patch-fixing episode.")
    run_p.add_argument("--repo", type=Path, required=True, help="Local git repository path.")
    run_p.add_argument("--base-commit", required=True, help="Base commit SHA to check out.")
    issue_group = run_p.add_mutually_exclusive_group(required=True)
    issue_group.add_argument("--issue", help="GitHub issue text.")
    issue_group.add_argument("--issue-file", type=Path, help="Read issue text from a UTF-8 file.")
    run_p.add_argument("--instance-id", help="Optional task instance identifier.")
    run_p.add_argument("--group", choices=[g.value for g in ExperimentGroup], default="b0")
    add_sub_arguments(run_p, local=True)
    run_p.add_argument("--main-model", type=Path, help="Path to Main Qwen3-1.7B checkpoint.")
    run_p.add_argument("--adapter", type=Path, help="Optional unmerged PEFT LoRA adapter path.")
    run_p.add_argument(
        "--data-dir",
        type=Path,
        default=os.getenv("COPATCH_DATA_DIR", "../../data"),
        help="Default local model directory.",
    )
    run_p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    run_p.add_argument("--work-root", type=Path, help="Parent directory for run folder.")
    run_p.add_argument(
        "--image",
        required=True,
        help="Required Docker image tag; candidate commands always execute inside Docker.",
    )
    run_p.add_argument("--regression-cmd", help="Override default pytest regression command.")
    run_p.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="medium")
    run_p.add_argument("--max-turns", type=int, choices=[1, 2, 3], default=3)
    run_p.add_argument("--total-tokens", type=int, default=32768)
    run_p.add_argument("--timeout", type=int, default=600)
    run_p.add_argument("--seed", type=int, default=0)

    sft_p = subparsers.add_parser("filter-sft", help="Run the 5-stage SFT quality sieve.")
    sft_p.add_argument("--input", type=Path, required=True, help="Input SFTSample JSONL.")
    sft_p.add_argument("--output", type=Path, required=True, help="Filtered SFTSample JSONL.")
    sft_p.add_argument("--audit-output", type=Path, help="Optional 10% manual-audit JSONL.")
    sft_p.add_argument("--audit-ratio", type=float, default=0.10)
    sft_p.add_argument("--seed", type=int, default=42)

    sum_p = subparsers.add_parser("summarize", help="Summarize episode metrics from JSONL.")
    sum_p.add_argument("--episodes", type=Path, required=True, help="EpisodeRecord JSONL file.")

    build_p = subparsers.add_parser(
        "build-manifest",
        help="Build and freeze the Stage 0 250-task manifest and split public/private views.",
    )
    build_p.add_argument("--raw-dir", type=Path, default=Path("datasets/raw"))
    build_p.add_argument("--output", type=Path, default=Path("manifests/stage0_manifest.json"))
    build_p.add_argument("--prepared-dir", type=Path, default=Path("datasets/prepared"))
    build_p.add_argument("--grader-dir", type=Path, default=Path("grader_assets"))
    build_p.add_argument("--repos", nargs="+", help="5-6 SWE-Gym repos to include.")
    build_p.add_argument("--seed", type=int, default=20260401)

    mat_p = subparsers.add_parser(
        "materialize-manifest",
        help="Materialize public and host-only JSONL files from a frozen Stage 0 manifest.",
    )
    mat_p.add_argument("--manifest", type=Path, default=Path("manifests/stage0_manifest.json"))
    mat_p.add_argument("--raw-dir", type=Path, default=Path("datasets/raw"))
    mat_p.add_argument("--prepared-dir", type=Path, default=Path("datasets/prepared"))
    mat_p.add_argument("--grader-dir", type=Path, default=Path("grader_assets"))

    ver_p = subparsers.add_parser("verify-manifest", help="Verify a frozen Stage 0 manifest.")
    ver_p.add_argument("--manifest", type=Path, default=Path("manifests/stage0_manifest.json"))
    ver_p.add_argument("--prepared-dir", type=Path, help="Optional prepared dir to check leakage.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args, parser)
        if args.command == "filter-sft":
            return _cmd_filter_sft(args)
        if args.command == "summarize":
            return _cmd_summarize(args)
        if args.command == "build-manifest":
            return _cmd_build_manifest(args)
        if args.command == "materialize-manifest":
            return _cmd_materialize_manifest(args)
        if args.command == "verify-manifest":
            return _cmd_verify_manifest(args)
        parser.error(f"Unknown command: {args.command}")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"copatch: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
