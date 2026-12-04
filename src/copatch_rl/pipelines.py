"""Cloud pipelines for Stage 2 preflight, Waves 1/3/5 eval, Wave 2 SFT, and Wave 4 GRPO."""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from copatch_rl.agent import MAIN_PROMPT, EpisodeRunResult, Model, run_episode
from copatch_rl.cli import summarize_episodes
from copatch_rl.contracts import (
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    RunConfig,
    SFTSample,
    TaskSpec,
    Trajectory,
)
from copatch_rl.execution.project import (
    RepoWorkspace,
    export_and_verify_patch,
    extract_repo_from_docker_image,
    verify_clean_git_history,
)
from copatch_rl.models.project import LocalQwen, format_chat_prompt
from copatch_rl.training.config import HarnessSettings, TrainingSettings
from copatch_rl.training.reward import Grade, reward_episode
from copatch_rl.training.rollout import (
    GroupVarianceKind,
    TrainingAdapter,
    classify_group_variance,
)

WorkspaceFactory = Callable[[TaskSpec, str], RepoWorkspace]


def load_tasks_jsonl(path: Path) -> list[TaskSpec]:
    """Load host-only TaskSpec rows from a UTF-8 LF-delimited JSONL file."""
    tasks: list[TaskSpec] = []
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            tasks.append(TaskSpec.model_validate_json(line))
    return tasks


def load_sft_samples_jsonl(path: Path) -> list[SFTSample]:
    """Load filtered SFTSample records from a UTF-8 LF-delimited JSONL file."""
    samples: list[SFTSample] = []
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            samples.append(SFTSample.model_validate_json(line))
    return samples


def make_docker_workspace_factory(
    *,
    repo_cache_dir: Path,
    workspaces_dir: Path,
    pull_if_missing: bool = False,
) -> WorkspaceFactory:
    """Create isolated per-episode Docker RepoWorkspaces extracted from prebuilt SWE images."""
    cache_root = Path(repo_cache_dir).expanduser().resolve()
    work_root = Path(workspaces_dir).expanduser().resolve()

    def _factory(task: TaskSpec, episode_id: str) -> RepoWorkspace:
        if not task.image_tag:
            raise ValueError(f"Task {task.instance_id} requires a Docker image_tag")
        cached_repo = extract_repo_from_docker_image(
            task.image_tag,
            cache_root / task.instance_id,
            pull_if_missing=pull_if_missing,
        )
        return RepoWorkspace(
            work_root / episode_id,
            cached_repo,
            task.base_commit,
            image_tag=task.image_tag,
            use_docker=True,
            sanitize=True,
        )

    return _factory


def _append_jsonl_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_existing_episodes(path: Path) -> dict[str, EpisodeRecord]:
    if not path.exists():
        return {}
    records: dict[str, EpisodeRecord] = {}
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            ep = EpisodeRecord.model_validate_json(line)
            records[ep.instance_id] = ep
    return records


class HarnessEpisodeRunner:
    """EpisodeRunner bridge connecting run_episode() to TrainingAdapter.sample_group()."""

    def __init__(
        self,
        *,
        workspace_factory: WorkspaceFactory,
        sub_model: Model,
        main_model: Model,
        run_id: str,
        harness: HarnessSettings,
        grpo_temperature: float = 1.0,
        grpo_generator: object | None = None,
    ) -> None:
        self._workspace_factory = workspace_factory
        self._sub_model = sub_model
        self._main_model = main_model
        self._run_id = run_id
        self._harness = harness
        self._grpo_temperature = grpo_temperature
        self._grpo_generator = grpo_generator
        self._results: dict[str, tuple[EpisodeRunResult, RunConfig]] = {}

    def run_episode(
        self, task: TaskSpec, config: RunConfig, *, episode_id: str, group_id: str
    ) -> EpisodeRecord:
        workspace = self._workspace_factory(task, episode_id)
        result = run_episode(
            task,
            config,
            workspace,
            sub_model=self._sub_model,
            main_model=self._main_model,
            episode_id=episode_id,
            run_id=self._run_id,
            group_id=group_id,
            harness=self._harness,
            sample_for_grpo=True,
            grpo_temperature=self._grpo_temperature,
            grpo_generator=self._grpo_generator,
        )
        self._results[episode_id] = (result, config)
        return result.episode

    def trajectory(self, episode_id: str, *, for_grpo: bool = True) -> Trajectory:
        if episode_id not in self._results:
            raise ValueError(f"Unknown episode_id: {episode_id}")
        result, config = self._results[episode_id]
        if for_grpo and not result.main_generations:
            raise ValueError(f"Episode {episode_id} recorded no Main generations for GRPO")
        return Trajectory(
            episode=result.episode,
            main_generations=result.main_generations,
            base_commit=result.episode.base_commit,
            env_seed=config.seed,
        )


def run_batch_evaluation(
    tasks: Sequence[TaskSpec],
    *,
    config: RunConfig,
    workspace_factory: WorkspaceFactory,
    sub_model: Model,
    grade: Grade,
    output_dir: Path,
    main_model: Model | None = None,
    harness: HarnessSettings | None = None,
    run_id: str | None = None,
    resume: bool = True,
    retry_infra_on_resume: bool = True,
    seal_results: bool = False,
    extract_sft_path: Path | None = None,
) -> dict[str, object]:
    """Run B0-B4 evaluation or Wave-1 teacher collection over a manifest split with resume."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = output_dir / "episodes.jsonl"
    settings = harness or HarnessSettings()
    effective_run_id = run_id or f"{config.experiment_group.value}-{config.policy_version}"

    existing = _load_existing_episodes(episodes_path) if resume else {}
    final_by_id: dict[str, EpisodeRecord] = dict(existing)
    extracted_sft_count = 0

    for idx, task in enumerate(tasks, 1):
        prev = existing.get(task.instance_id)
        if prev is not None:
            is_fault = prev.ended_by in (ErrorCode.INFRA_ERROR, ErrorCode.DELIVERY_FAULT) or (
                prev.grade is not None and prev.grade.status in ("INFRA_ERROR", "DELIVERY_FAULT")
            )
            if not (retry_infra_on_resume and is_fault):
                continue

        episode_id = f"{effective_run_id}-{idx:03d}"
        workspace = workspace_factory(task, episode_id)
        run_res = run_episode(
            task,
            config,
            workspace,
            sub_model=sub_model,
            main_model=main_model,
            episode_id=episode_id,
            run_id=effective_run_id,
            harness=settings,
            sample_for_grpo=False,
        )
        scored = reward_episode(run_res.episode, task.difficulty, grade)
        _append_jsonl_atomic(episodes_path, scored.model_dump_json())
        final_by_id[task.instance_id] = scored

        if extract_sft_path is not None and scored.grade is not None:
            for turn_idx, turn_outcome in enumerate(scored.turns):
                if turn_idx >= len(run_res.main_contexts):
                    continue
                visible_ctx = run_res.main_contexts[turn_idx]
                if not visible_ctx:
                    continue
                prior_roles = (
                    run_res.prior_roles_by_turn[turn_idx]
                    if turn_idx < len(run_res.prior_roles_by_turn)
                    else ()
                )
                sample = SFTSample(
                    source="real_run",
                    instance_id=task.instance_id,
                    episode_id=scored.episode_id,
                    turn=turn_outcome.turn,
                    difficulty=task.difficulty,
                    prior_roles=prior_roles,
                    visible_context=visible_ctx,
                    target_output=turn_outcome.raw_output,
                    score_status="graded" if scored.grade.status == "GRADED" else "infra_error",
                    grade=scored.grade if scored.grade.status == "GRADED" else None,
                )
                _append_jsonl_atomic(extract_sft_path, sample.model_dump_json())
                extracted_sft_count += 1

    ordered = [final_by_id[t.instance_id] for t in tasks if t.instance_id in final_by_id]
    if seal_results:
        seal_meta = {
            "sealed": True,
            "experiment_group": config.experiment_group.value,
            "policy_version": config.policy_version,
            "completed": len(ordered),
            "total": len(tasks),
            "episodes_path": str(episodes_path),
        }
        (output_dir / "sealed_status.json").write_text(
            json.dumps(seal_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return seal_meta

    summary = summarize_episodes(ordered)
    report: dict[str, object] = {
        "sealed": False,
        "experiment_group": config.experiment_group.value,
        "policy_version": config.policy_version,
        "completed": len(ordered),
        "total": len(tasks),
        "episodes_path": str(episodes_path),
        "extracted_sft_samples": extracted_sft_count,
        "summary": summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_stage2_preflight(
    smoke_tasks: Sequence[TaskSpec],
    *,
    workspace_factory: WorkspaceFactory,
    sub_model: Model,
    grade: Grade,
    base_model_path: Path,
    settings: TrainingSettings,
    output_dir: Path,
    device: str = "cpu",
    hourly_gpu_rate_cny: float = 1.58,
) -> dict[str, object]:
    """Run Stage 2 mandatory 3-item preflight: calibration, 6-task B0, temp-LoRA G=4 check."""
    import torch

    from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
    from copatch_rl.training.grpo_adapter import main_logprobs
    from copatch_rl.training.model_setup import prepare_sft_training, reference_weights_digest

    if not smoke_tasks:
        raise ValueError("Stage 2 preflight requires at least one smoke task")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cal_task = smoke_tasks[0]

    # --- Item 1: 1-task Grader calibration + Git history sanitation check ---
    ws_empty = workspace_factory(cal_task, "stage2-cal-empty")
    verify_clean_git_history(ws_empty.repo, cal_task.base_commit)
    empty_patch = export_and_verify_patch(ws_empty, cal_task.instance_id)
    empty_grade = grade(empty_patch)
    empty_ok = (
        empty_patch.is_empty
        and empty_patch.apply_verified
        and empty_grade.status == "EMPTY_PATCH"
        and not empty_grade.resolved
    )

    gold_ok = False
    gold_status = "SKIPPED_NO_REFERENCE_PATCH"
    gold_error: str | None = None
    if cal_task.reference_patch:
        ws_gold = workspace_factory(cal_task, "stage2-cal-gold")
        verify_clean_git_history(ws_gold.repo, cal_task.base_commit)
        applied = subprocess.run(
            ["git", "apply", "-"],
            cwd=ws_gold.repo,
            input=cal_task.reference_patch.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if applied.returncode != 0:
            gold_status = "GOLD_APPLY_FAILED"
            gold_error = applied.stderr.decode("utf-8", errors="replace").strip()
        else:
            gold_patch = export_and_verify_patch(ws_gold, cal_task.instance_id)
            gold_grade = grade(gold_patch)
            gold_status = gold_grade.status
            gold_ok = bool(
                gold_patch.apply_verified and gold_grade.status == "GRADED" and gold_grade.resolved
            )
            if not gold_ok:
                gold_error = gold_grade.error_detail or "reference patch did not resolve"

    item1 = {
        "instance_id": cal_task.instance_id,
        "git_history_sanitized": True,
        "empty_patch_ok": empty_ok,
        "empty_patch_status": empty_grade.status,
        "reference_patch_ok": gold_ok,
        "reference_patch_status": gold_status,
        "reference_patch_error": gold_error,
    }

    # --- Item 2: 6-task B0 health check (cold vs steady-state timing) ---
    b0_cfg = RunConfig(
        experiment_group=ExperimentGroup.B0,
        mode="local",
        policy_version="stage2-b0-smoke",
        seed=settings.model.init_seed,
    )
    b0_report = run_batch_evaluation(
        smoke_tasks,
        config=b0_cfg,
        workspace_factory=workspace_factory,
        sub_model=sub_model,
        grade=grade,
        output_dir=output_dir / "item2_b0_smoke",
        harness=settings.harness,
        run_id="stage2-b0",
        resume=False,
    )
    b0_ep_path = output_dir / "item2_b0_smoke" / "episodes.jsonl"
    b0_episodes = list(_load_existing_episodes(b0_ep_path).values())
    b0_times = [ep.elapsed_s for ep in b0_episodes]
    cold_s = b0_times[0] if b0_times else 0.0
    steady_s = statistics.median(b0_times[1:]) if len(b0_times) > 1 else cold_s
    nonzero_f2p = sum(
        1
        for ep in b0_episodes
        if ep.grade is not None and ep.grade.status == "GRADED" and (ep.grade.f2p_passed or 0) > 0
    )
    item2 = {
        "tasks_run": len(b0_episodes),
        "nonzero_f2p_tasks": nonzero_f2p,
        "cold_start_episode_s": round(cold_s, 3),
        "steady_state_median_episode_s": round(steady_s, 3),
        "b0_summary": b0_report["summary"],
    }

    # --- Item 3: 1-group G=4 disposable temp-LoRA engineering preflight + resume check ---
    temp_model, temp_tok, temp_opt = prepare_sft_training(settings, base_model_path, device=device)
    temp_identity = {
        "stage": "stage2-temp-preflight-do-not-reuse",
        "base_model": str(base_model_path),
    }
    temp_main = LocalQwen.from_loaded(
        temp_model, temp_tok, name="stage2-temp-preflight-do-not-reuse"
    )
    grpo_cfg = RunConfig(
        experiment_group=ExperimentGroup.B4,
        mode="local",
        policy_version="stage2-temp-preflight-do-not-reuse",
        seed=settings.model.init_seed,
    )
    gen = torch.Generator(device="cpu").manual_seed(settings.model.init_seed)

    def _make_runner(task: TaskSpec, cfg: RunConfig, ep_id: str) -> HarnessEpisodeRunner:
        return HarnessEpisodeRunner(
            workspace_factory=workspace_factory,
            sub_model=sub_model,
            main_model=temp_main,
            run_id="stage2-preflight-g4",
            harness=settings.harness,
            grpo_temperature=settings.grpo.temperature,
            grpo_generator=gen,
        )

    t0 = time.monotonic()
    adapter = TrainingAdapter(_make_runner, grade)
    group = adapter.sample_group(
        cal_task,
        grpo_cfg,
        group_size=settings.grpo.group_size,
        max_infra_retries=settings.grpo.max_infra_retries,
        group_id="stage2-g4",
    )
    g4_elapsed_s = time.monotonic() - t0
    variance_kind = classify_group_variance(group)

    # Verify old_logprobs recomputation parity under the exact untruncated sampling distribution.
    max_logprob_err = 0.0
    turns_checked = 0
    for trace in group.trajectories:
        for turn_gen in trace.main_generations:
            with torch.no_grad():
                recomputed = main_logprobs(temp_model, turn_gen)
            recorded = recomputed.new_tensor(
                [
                    val
                    for val, keep in zip(turn_gen.old_logprobs, turn_gen.loss_mask, strict=True)
                    if keep
                ]
            )
            err = float((recomputed - recorded).abs().max().item())
            max_logprob_err = max(max_logprob_err, err)
            turns_checked += 1

    # Verify atomic checkpoint save & reload preserves reference_digest and sampler state.
    ckpt_path = output_dir / "item3_temp_preflight.pt"
    ref_digest = reference_weights_digest(temp_model)
    saved_state = CheckpointState(global_step=0, sampler_state={"epoch": 0, "cursor": 1})
    save_checkpoint(ckpt_path, temp_model, temp_opt, identity=temp_identity, state=saved_state)
    restored_state = load_checkpoint(ckpt_path, temp_model, temp_opt, identity=temp_identity)
    ckpt_ok = restored_state == saved_state and reference_weights_digest(temp_model) == ref_digest

    est_140_groups_hours = (g4_elapsed_s * 140) / 3600.0
    item3 = {
        "group_complete": group.complete,
        "trajectories": len(group.trajectories),
        "variance_kind": variance_kind.value,
        "turns_checked": turns_checked,
        "max_old_logprob_abs_err": max_logprob_err,
        "logprob_parity_ok": (
            turns_checked > 0 and max_logprob_err <= settings.grpo.on_policy_tolerance
        ),
        "checkpoint_roundtrip_ok": ckpt_ok,
        "group_elapsed_s": round(g4_elapsed_s, 3),
        "projected_140_groups_hours": round(est_140_groups_hours, 2),
        "projected_140_groups_cny": round(est_140_groups_hours * hourly_gpu_rate_cny, 2),
        "disposable_temp_lora_only": True,
    }

    report = {
        "item1_calibration": item1,
        "item2_b0_smoke": item2,
        "item3_temp_lora_g4": item3,
        "all_engineering_checks_passed": bool(
            item1["empty_patch_ok"]
            and (item1["reference_patch_ok"] or not cal_task.reference_patch)
            and item3["group_complete"]
            and item3["logprob_parity_ok"]
            and item3["checkpoint_roundtrip_ok"]
        ),
    }
    (output_dir / "stage2_preflight_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _tokenize_sft_sample(
    sample: SFTSample,
    tokenizer: object,
    *,
    real_run_weight: float,
    synthetic_weight: float,
) -> object:
    from copatch_rl.training.sft import SFTDecision

    prompt_text = format_chat_prompt(tokenizer, MAIN_PROMPT, sample.visible_context)
    prefix_ids = tuple(
        int(tok)
        for tok in tokenizer(prompt_text, add_special_tokens=False)["input_ids"]  # type: ignore[operator]
    )
    target_ids = list(
        int(tok)
        for tok in tokenizer(sample.target_output, add_special_tokens=False)["input_ids"]  # type: ignore[operator]
    )
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and (not target_ids or target_ids[-1] != eos_id):
        target_ids.append(eos_id)
    if not prefix_ids or not target_ids:
        raise ValueError(
            f"Empty tokenization for SFT sample {sample.instance_id} turn {sample.turn}"
        )
    weight = real_run_weight if sample.source == "real_run" else synthetic_weight
    return SFTDecision(
        input_ids=prefix_ids,
        generated_ids=tuple(target_ids),
        loss_mask=(True,) * len(target_ids),
        weight=weight,
    )


def run_sft_pipeline(
    samples: Sequence[SFTSample],
    *,
    base_model_path: Path,
    settings: TrainingSettings,
    output_dir: Path,
    device: str = "cpu",
    batch_size: int = 4,
    verify_dual_export: bool = True,
    verify_tolerance: float | None = None,
) -> dict[str, object]:
    """Wave 2: Train B3 Main LoRA via SFT, export b3_sft_lora/ + b3_merged/, verify parity."""
    import torch

    from copatch_rl.training.model_setup import (
        export_b3_artifacts,
        prepare_sft_training,
        verify_b3_dual_export,
    )
    from copatch_rl.training.sft import sft_step

    if not samples:
        raise ValueError("Wave 2 SFT requires at least one filtered SFTSample")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, optimizer = prepare_sft_training(settings, base_model_path, device=device)

    decisions = [
        _tokenize_sft_sample(
            sample,
            tokenizer,
            real_run_weight=settings.sft.real_run_weight,
            synthetic_weight=settings.sft.synthetic_weight,
        )
        for sample in samples
    ]

    rng = random.Random(settings.model.init_seed)
    step_losses: list[float] = []
    for _epoch in range(settings.sft.epochs):
        order = list(range(len(decisions)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = [decisions[idx] for idx in order[start : start + batch_size]]
            loss = sft_step(model, optimizer, batch)  # type: ignore[arg-type]
            step_losses.append(loss)

    artifacts = export_b3_artifacts(model, tokenizer, output_dir)
    if verify_dual_export:
        sample_prefix = decisions[0].input_ids  # type: ignore[attr-defined]
        tol = (
            verify_tolerance
            if verify_tolerance is not None
            else (1e-3 if settings.model.dtype == "float32" else 2e-2)
        )
        verify_b3_dual_export(
            base_model_path,
            artifacts,
            sample_prefix,
            dtype=torch.float32,
            tolerance=tol,
        )

    report = {
        "samples_total": len(samples),
        "real_run_samples": sum(1 for s in samples if s.source == "real_run"),
        "synthetic_samples": sum(1 for s in samples if s.source == "synthetic"),
        "epochs": settings.sft.epochs,
        "optimizer_steps": len(step_losses),
        "initial_loss": step_losses[0] if step_losses else None,
        "final_loss": step_losses[-1] if step_losses else None,
        "b3_sft_lora_dir": str(artifacts.sft_lora_dir),
        "b3_merged_dir": str(artifacts.merged_dir),
        "lora_digest": artifacts.lora_digest,
        "merged_digest": artifacts.merged_digest,
        "dual_export_verified": verify_dual_export,
    }
    (output_dir / "sft_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


@dataclass(frozen=True)
class GRPORunSummary:
    updates_completed: int
    groups_sampled: int
    best_status: str
    recommended_id: str
    b4_best_dir: Path | None
    metrics_path: Path


def run_grpo_pipeline(
    train_tasks: Sequence[TaskSpec],
    dev_tasks: Sequence[TaskSpec],
    *,
    b3_merged_path: Path,
    b3_dev_metrics: object,
    settings: TrainingSettings,
    workspace_factory: WorkspaceFactory,
    sub_model: Model,
    grade: Grade,
    output_dir: Path,
    epochs: float = 2.0,
    max_groups: int | None = None,
    device: str = "cpu",
    resume: bool = True,
) -> dict[str, object]:
    """Wave 4: Serial GRPO from sealed b3_merged/ with zero-VRAM KL, Dev eval, and atomic resume."""
    import torch

    from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
    from copatch_rl.training.grpo_adapter import (
        CheckpointMetrics,
        grpo_step,
        select_best_checkpoint,
    )
    from copatch_rl.training.model_setup import prepare_grpo_from_b3, reference_weights_digest

    if not train_tasks:
        raise ValueError("GRPO requires at least one train task")
    if not isinstance(b3_dev_metrics, CheckpointMetrics):
        raise ValueError("b3_dev_metrics must be a CheckpointMetrics instance")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "latest.pt"
    metrics_path = output_dir / "grpo_metrics.jsonl"
    dev_history_path = output_dir / "dev_checkpoints.jsonl"

    model, tokenizer, optimizer = prepare_grpo_from_b3(settings, b3_merged_path, device=device)
    identity = {
        "stage": "wave4-grpo-b4",
        "b3_merged_path": str(Path(b3_merged_path).expanduser().resolve()),
    }

    # Build deterministic task sequence across epochs.
    total_planned = int(math.ceil(len(train_tasks) * epochs))
    schedule_rng = random.Random(settings.model.init_seed)
    schedule_indices: list[int] = []
    while len(schedule_indices) < total_planned:
        epoch_order = list(range(len(train_tasks)))
        schedule_rng.shuffle(epoch_order)
        schedule_indices.extend(epoch_order)
    schedule_indices = schedule_indices[:total_planned]
    if max_groups is not None:
        schedule_indices = schedule_indices[:max_groups]

    cursor = 0
    updates_completed = 0
    counters: dict[str, int] = {
        "planned_groups": len(schedule_indices),
        "sampled_groups": 0,
        "complete_groups": 0,
        "code_score_diff_groups": 0,
        "aux_only_diff_groups": 0,
        "homogeneous_groups": 0,
        "incomplete_groups": 0,
    }
    dev_candidates: list[CheckpointMetrics] = []

    if resume and latest_ckpt.exists():
        restored = load_checkpoint(latest_ckpt, model, optimizer, identity=identity)
        updates_completed = restored.global_step
        cursor = int(restored.sampler_state.get("cursor", 0))  # type: ignore[arg-type]
        for key in list(counters):
            if key in restored.sampler_state and key != "planned_groups":
                counters[key] = int(restored.sampler_state[key])  # type: ignore[arg-type]
        if dev_history_path.exists():
            with dev_history_path.open(encoding="utf-8", newline="\n") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    dev_candidates.append(CheckpointMetrics(**row))

    initial_ref_digest = reference_weights_digest(model)
    best_dir: Path | None = None

    def _run_dev_eval(update_idx: int) -> CheckpointMetrics:
        ckpt_id = f"b4-u{update_idx:04d}"
        eval_main = LocalQwen.from_loaded(model, tokenizer, name=ckpt_id)
        eval_cfg = RunConfig(
            experiment_group=ExperimentGroup.B4,
            mode="local",
            policy_version=ckpt_id,
            seed=settings.model.init_seed,
        )
        dev_out = output_dir / "dev_evals" / ckpt_id
        dev_rep = run_batch_evaluation(
            dev_tasks,
            config=eval_cfg,
            workspace_factory=workspace_factory,
            sub_model=sub_model,
            main_model=eval_main,
            grade=grade,
            output_dir=dev_out,
            harness=settings.harness,
            run_id=ckpt_id,
            resume=False,
        )
        summ = dev_rep["summary"]
        assert isinstance(summ, dict)
        metrics = CheckpointMetrics(
            checkpoint_id=ckpt_id,
            resolved_count=int(summ.get("resolved_count", 0)),
            mean_f2p=float(summ.get("mean_f2p_rate", 0.0)),
            mean_total_tokens=float(summ.get("mean_total_tokens", 0.0)),
            updates_completed=update_idx,
        )
        snap_dir = ckpt_dir / ckpt_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(snap_dir)
        _append_jsonl_atomic(
            dev_history_path,
            json.dumps(
                {
                    "checkpoint_id": metrics.checkpoint_id,
                    "resolved_count": metrics.resolved_count,
                    "mean_f2p": metrics.mean_f2p,
                    "mean_total_tokens": metrics.mean_total_tokens,
                    "updates_completed": metrics.updates_completed,
                },
                ensure_ascii=False,
            ),
        )
        return metrics

    while cursor < len(schedule_indices):
        task = train_tasks[schedule_indices[cursor]]
        policy_version = f"b4-u{updates_completed:04d}-g{cursor:04d}"
        live_main = LocalQwen.from_loaded(model, tokenizer, name=policy_version)
        group_cfg = RunConfig(
            experiment_group=ExperimentGroup.B4,
            mode="local",
            policy_version=policy_version,
            seed=settings.model.init_seed + cursor,
        )
        group_gen = torch.Generator(device="cpu").manual_seed(
            settings.model.init_seed * 10007 + cursor
        )

        def _make_runner(t: TaskSpec, cfg: RunConfig, ep_id: str) -> HarnessEpisodeRunner:
            return HarnessEpisodeRunner(
                workspace_factory=workspace_factory,
                sub_model=sub_model,
                main_model=live_main,
                run_id=f"grpo-g{cursor:04d}",
                harness=settings.harness,
                grpo_temperature=settings.grpo.temperature,
                grpo_generator=group_gen,
            )

        t0 = time.monotonic()
        adapter = TrainingAdapter(_make_runner, grade)
        group = adapter.sample_group(
            task,
            group_cfg,
            group_size=settings.grpo.group_size,
            max_infra_retries=settings.grpo.max_infra_retries,
            group_id=f"g{cursor:04d}",
        )
        step = grpo_step(
            model,
            optimizer,
            group,
            difficulty=task.difficulty,
            completion_budget=settings.grpo.completion_budget,
            clip_epsilon=settings.grpo.clip_epsilon,
            kl_beta=settings.grpo.kl_beta,
            on_policy_tolerance=settings.grpo.on_policy_tolerance,
        )
        elapsed_s = time.monotonic() - t0

        counters["sampled_groups"] += 1
        if group.complete:
            counters["complete_groups"] += 1
        if step.variance_kind == GroupVarianceKind.CODE_SCORE_DIFF:
            counters["code_score_diff_groups"] += 1
        elif step.variance_kind == GroupVarianceKind.AUX_ONLY_DIFF:
            counters["aux_only_diff_groups"] += 1
        elif step.variance_kind == GroupVarianceKind.HOMOGENEOUS:
            counters["homogeneous_groups"] += 1
        else:
            counters["incomplete_groups"] += 1

        if step.updated:
            updates_completed += 1
        if reference_weights_digest(model) != initial_ref_digest:
            raise RuntimeError("Frozen B3 reference weights mutated during GRPO")

        all_invalid_yaml = bool(
            group.trajectories
            and all(
                all(not turn.dag_valid for turn in tr.episode.turns) for tr in group.trajectories
            )
        )
        rewards = [tr.episode.reward for tr in group.trajectories if tr.episode.reward is not None]
        mean_reward = sum(rewards) / len(rewards) if rewards else None
        all_turns = [turn for tr in group.trajectories for turn in tr.episode.turns]
        dag_valid_rate = (
            sum(1 for t in all_turns if t.dag_valid) / len(all_turns) if all_turns else 0.0
        )

        cursor += 1
        state = CheckpointState(
            global_step=updates_completed,
            sampler_state={"cursor": cursor, **counters},
        )
        save_checkpoint(latest_ckpt, model, optimizer, identity=identity, state=state)

        metric_row = {
            "group_index": cursor - 1,
            "instance_id": task.instance_id,
            "difficulty": task.difficulty.value,
            "variance_kind": step.variance_kind.value,
            "updated": step.updated,
            "updates_completed": updates_completed,
            "mean_reward": mean_reward,
            "dag_executable_turn_rate": dag_valid_rate,
            "active_tokens": step.active_tokens,
            "per_episode_active_tokens": list(step.per_episode_active_tokens),
            "loss": step.loss,
            "mean_kl": step.mean_kl,
            "grad_norm": step.grad_norm,
            "all_invalid_yaml_group": all_invalid_yaml,
            "group_elapsed_s": round(elapsed_s, 3),
            "reference_digest": step.reference_digest,
        }
        _append_jsonl_atomic(metrics_path, json.dumps(metric_row, ensure_ascii=False))

        if (
            step.updated
            and dev_tasks
            and updates_completed % settings.grpo.dev_eval_every_updates == 0
        ):
            dev_candidates.append(_run_dev_eval(updates_completed))

    # Ensure the final updated checkpoint is evaluated on Dev if not just evaluated.
    if (
        updates_completed > 0
        and dev_tasks
        and all(c.updates_completed != updates_completed for c in dev_candidates)
    ):
        dev_candidates.append(_run_dev_eval(updates_completed))

    selection = select_best_checkpoint(b3_dev_metrics, dev_candidates)
    if selection.best_candidate is not None:
        best_dir = ckpt_dir / selection.best_candidate.checkpoint_id

    final_report = {
        "updates_completed": updates_completed,
        "counters": counters,
        "reference_digest_verified": reference_weights_digest(model) == initial_ref_digest,
        "selection_status": selection.status,
        "beats_b3": selection.beats_b3,
        "recommended_id": selection.recommended_id,
        "best_candidate": (
            {
                "checkpoint_id": selection.best_candidate.checkpoint_id,
                "resolved_count": selection.best_candidate.resolved_count,
                "mean_f2p": selection.best_candidate.mean_f2p,
                "mean_total_tokens": selection.best_candidate.mean_total_tokens,
                "updates_completed": selection.best_candidate.updates_completed,
            }
            if selection.best_candidate is not None
            else None
        ),
        "b4_best_adapter_dir": str(best_dir) if best_dir is not None else None,
        "latest_checkpoint": str(latest_ckpt),
        "metrics_path": str(metrics_path),
    }
    (output_dir / "grpo_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return final_report
