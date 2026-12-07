"""Cloud pipelines for Stage 2 preflight, Waves 1/3/5 eval, Wave 2 SFT, and Wave 4 GRPO."""

from __future__ import annotations

import hashlib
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
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    Role,
    RunConfig,
    SFTSample,
    TaskSpec,
    Trajectory,
)
from copatch_rl.execution.project import (
    RepoWorkspace,
    dir_size_bytes,
    export_and_verify_patch,
    extract_repo_from_docker_image,
    reclaim_workspace_trees,
    verify_clean_git_history,
)
from copatch_rl.models.project import CompatibleAPI, DeepSeek, LocalQwen, format_chat_prompt
from copatch_rl.training.config import HarnessSettings, TrainingSettings
from copatch_rl.training.reward import Grade, reward_episode
from copatch_rl.training.rollout import (
    GroupVarianceKind,
    RolloutGroup,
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


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def task_list_sha256(tasks: Sequence[TaskSpec]) -> str:
    """Deterministic SHA-256 fingerprint of an ordered frozen task list."""
    encoded = json.dumps([t.instance_id for t in tasks], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _model_identity(
    model: Model | None,
    weights_sha256: str | None,
    adapter_path: str | None,
    adapter_enabled: bool | None,
) -> dict[str, object]:
    state_fn = getattr(model, "adapter_state", None)
    state = state_fn() if callable(state_fn) else {}
    if isinstance(model, LocalQwen) and weights_sha256 is None:
        from copatch_rl.training.model_setup import parameters_digest

        weights_sha256 = parameters_digest(list(model.model.named_parameters()))
    return {
        "main_model_id": model.name if model is not None else None,
        "base_model_id": state.get("base_path"),
        "adapter_path": state.get("adapter_path", adapter_path),
        "adapter_enabled": state.get("adapter_enabled", bool(adapter_enabled)),
        "main_weights_sha256": weights_sha256,
    }


def _episode_is_settled(ep: EpisodeRecord) -> bool:
    return (
        ep.ended_by not in (ErrorCode.INFRA_ERROR, ErrorCode.DELIVERY_FAULT)
        and ep.grade is not None
        and ep.grade.scored
    )


def _save_workspace_audit_artifacts(workspace: RepoWorkspace, scored: EpisodeRecord) -> None:
    """Persist scored episode record and verified patch before any workspace tree reclamation."""
    (workspace.root / "episode.json").write_text(
        scored.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    if scored.patch is not None and not scored.patch.is_empty:
        (workspace.root / "candidate.patch").write_text(
            scored.patch.patch_text, encoding="utf-8", newline="\n"
        )


def _persist_teacher_turn_traces(
    traces_path: Path,
    task: TaskSpec,
    run_res: EpisodeRunResult,
) -> None:
    """Persist Main turn contexts before writing episodes.jsonl so SFT extraction is crash-safe."""
    for turn_idx, turn_outcome in enumerate(run_res.episode.turns):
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
        row = {
            "episode_id": run_res.episode.episode_id,
            "instance_id": task.instance_id,
            "turn": int(turn_outcome.turn),
            "difficulty": task.difficulty.value,
            "prior_roles": [role.value for role in prior_roles],
            "visible_context": visible_ctx,
            "target_output": turn_outcome.raw_output,
        }
        _append_jsonl_atomic(traces_path, json.dumps(row, ensure_ascii=False))


def _backfill_sft_samples(
    episodes_in_order: Sequence[EpisodeRecord],
    traces_path: Path,
    extract_sft_path: Path,
) -> tuple[int, int]:
    """Extract missing GRADED real_run SFT samples from persisted traces with dedup."""
    seen_keys: set[tuple[str, int]] = set()
    if extract_sft_path.exists():
        with extract_sft_path.open(encoding="utf-8", newline="\n") as handle:
            for line in handle:
                if not line.strip():
                    continue
                existing_sample = SFTSample.model_validate_json(line)
                seen_keys.add((existing_sample.episode_id, int(existing_sample.turn)))

    traces: dict[tuple[str, int], dict[str, object]] = {}
    if traces_path.exists():
        with traces_path.open(encoding="utf-8", newline="\n") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                traces[(str(row["episode_id"]), int(row["turn"]))] = row

    added = 0
    for ep in episodes_in_order:
        # Only completed test runs provide teacher supervision.
        if ep.grade is None or ep.grade.status != "GRADED":
            continue
        for turn_outcome in ep.turns:
            key = (ep.episode_id, int(turn_outcome.turn))
            if key in seen_keys:
                continue
            trace = traces.get(key)
            if trace is None:
                continue
            visible_ctx = str(trace.get("visible_context", ""))
            if not visible_ctx:
                continue
            prior_roles = tuple(Role(str(r)) for r in trace.get("prior_roles", []))  # type: ignore[union-attr]
            sample = SFTSample(
                source="real_run",
                instance_id=ep.instance_id,
                episode_id=ep.episode_id,
                turn=turn_outcome.turn,
                difficulty=Difficulty(str(trace["difficulty"])),
                prior_roles=prior_roles,
                visible_context=visible_ctx,
                target_output=str(trace.get("target_output", turn_outcome.raw_output)),
                score_status="graded",
                grade=ep.grade,
            )
            _append_jsonl_atomic(extract_sft_path, sample.model_dump_json())
            seen_keys.add(key)
            added += 1
    return added, len(seen_keys)


def persist_group_trajectories(
    path: Path,
    group: RolloutGroup,
    *,
    group_index: int | None = None,
) -> int:
    """Persist every trajectory in a GRPO rollout group to private JSONL for audit."""
    count = 0
    for trace in group.trajectories:
        record = {
            "group_id": group.group_id,
            "group_index": group_index,
            "policy_version": trace.episode.policy_version,
            "instance_id": trace.episode.instance_id,
            "episode_id": trace.episode.episode_id,
            "trajectory": trace.model_dump(mode="json"),
        }
        _append_jsonl_atomic(path, json.dumps(record, ensure_ascii=False))
        count += 1
    return count


def load_persisted_trajectories(
    path: Path, *, group_id: str | None = None
) -> list[tuple[dict[str, object], Trajectory]]:
    """Reload persisted GRPO trajectories from disk independently of in-memory objects."""
    if not path.exists():
        return []
    loaded: list[tuple[dict[str, object], Trajectory]] = []
    seen: set[tuple[str | None, str]] = set()
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if group_id is not None and row.get("group_id") != group_id:
                continue
            trace = Trajectory.model_validate(row["trajectory"])
            key = (trace.episode.group_id, trace.episode.episode_id)
            if key in seen:
                raise ValueError(f"Duplicate episode in trajectory log: {key}")
            seen.add(key)
            loaded.append((row, trace))
    return loaded


def _restore_trajectory_log(path: Path, cursor: int, offset: int | None) -> None:
    """Drop only rollout data written after the last durable training checkpoint."""
    size = path.stat().st_size if path.exists() else 0
    if offset is None and cursor and size:  # Checkpoints saved before byte offsets were recorded.
        with path.open("rb") as handle:
            offset = 0
            for line in handle:
                if not line.endswith(b"\n") or json.loads(line)["group_index"] >= cursor:
                    break
                offset += len(line)
    offset = offset or 0
    if offset > size:
        raise ValueError("Trajectory log is shorter than its checkpoint")
    if offset < size:
        with path.open("r+b") as handle:
            handle.truncate(offset)


def verify_persisted_trajectories(
    path: Path,
    model: object,
    *,
    tolerance: float = 1e-3,
    group_id: str | None = None,
) -> dict[str, object]:
    """Reload persisted trajectories from disk, verify metadata/lengths, and recompute logprobs."""
    import torch

    from copatch_rl.training.grpo_adapter import main_logprobs

    rows = load_persisted_trajectories(path, group_id=group_id)
    if not rows:
        return {
            "trajectories_checked": 0,
            "turns_checked": 0,
            "max_abs_err": float("inf"),
            "passed": False,
            "error": "No persisted trajectories found on disk",
        }

    max_abs_err = 0.0
    turns_checked = 0
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()  # type: ignore[attr-defined]
    try:
        for row, trace in rows:
            if trace.episode.group_id != row.get("group_id"):
                return {
                    "trajectories_checked": len(rows),
                    "turns_checked": turns_checked,
                    "max_abs_err": float("inf"),
                    "passed": False,
                    "error": "Persisted trajectory group_id mismatch",
                }
            if trace.episode.policy_version != row.get("policy_version"):
                return {
                    "trajectories_checked": len(rows),
                    "turns_checked": turns_checked,
                    "max_abs_err": float("inf"),
                    "passed": False,
                    "error": "Persisted trajectory policy_version mismatch",
                }
            for turn_gen in trace.main_generations:
                if not (
                    len(turn_gen.generated_ids)
                    == len(turn_gen.old_logprobs)
                    == len(turn_gen.loss_mask)
                    and len(turn_gen.generated_ids) > 0
                ):
                    return {
                        "trajectories_checked": len(rows),
                        "turns_checked": turns_checked,
                        "max_abs_err": float("inf"),
                        "passed": False,
                        "error": "Persisted MainGeneration token/logprob/mask length mismatch",
                    }
                with torch.no_grad():
                    recomputed = main_logprobs(model, turn_gen)  # type: ignore[arg-type]
                recorded = recomputed.new_tensor(
                    [
                        val
                        for val, keep in zip(turn_gen.old_logprobs, turn_gen.loss_mask, strict=True)
                        if keep
                    ]
                )
                err = float((recomputed - recorded).abs().max().item())
                max_abs_err = max(max_abs_err, err)
                turns_checked += 1
    finally:
        if hasattr(model, "train"):
            model.train(was_training)  # type: ignore[attr-defined]

    passed = turns_checked > 0 and math.isfinite(max_abs_err) and max_abs_err <= tolerance
    return {
        "trajectories_checked": len(rows),
        "turns_checked": turns_checked,
        "max_abs_err": max_abs_err,
        "passed": passed,
        "error": None if passed else f"Recomputed max_abs_err {max_abs_err:.6g} > {tolerance}",
    }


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
        self._workspaces: dict[str, RepoWorkspace] = {}

    def run_episode(
        self, task: TaskSpec, config: RunConfig, *, episode_id: str, group_id: str
    ) -> EpisodeRecord:
        workspace = self._workspace_factory(task, episode_id)
        self._workspaces[episode_id] = workspace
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

    def reclaim_settled(self, group: RolloutGroup, *, reclaim: bool = True) -> dict[str, int]:
        """Persist episode audit files and reclaim settled workspaces; preserve faulted ones."""
        stats = {
            "reclaimed_bytes": 0,
            "peak_episode_bytes": 0,
            "settled_reclaimed_count": 0,
            "fault_preserved_count": 0,
        }
        for attempt in group.attempts:
            ep = attempt.episode
            ws = self._workspaces.get(ep.episode_id)
            if ws is None or not ws.root.exists():
                continue
            _save_workspace_audit_artifacts(ws, ep)
            ep_bytes = dir_size_bytes(ws.root)
            stats["peak_episode_bytes"] = max(stats["peak_episode_bytes"], ep_bytes)
            if _episode_is_settled(ep):
                if reclaim:
                    rec = reclaim_workspace_trees(ws)
                    stats["reclaimed_bytes"] += rec["reclaimed_bytes"]
                    stats["settled_reclaimed_count"] += 1
            else:
                stats["fault_preserved_count"] += 1
        return stats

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
    reclaim_workspaces: bool = True,
    adapter_path_override: str | None = None,
    adapter_enabled_override: bool | None = None,
    main_weights_sha256: str | None = None,
    on_after_episode_persisted: Callable[[EpisodeRecord], None] | None = None,
    only_instance_id: str | None = None,
) -> dict[str, object]:
    """Optionally run one task while keeping the full list for resume identity and reporting."""
    if only_instance_id is not None and not any(t.instance_id == only_instance_id for t in tasks):
        raise ValueError(f"Unknown instance_id in task list: {only_instance_id}")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = output_dir / "episodes.jsonl"
    identity_path = output_dir / "run_identity.json"
    traces_path = output_dir / "teacher_turn_traces.jsonl"
    settings = harness or HarnessSettings()
    effective_run_id = run_id or f"{config.experiment_group.value}-{config.policy_version}"

    current_identity = {
        "experiment_group": config.experiment_group.value,
        "policy_version": config.policy_version,
        "sub_model_id": sub_model.name,
        **_model_identity(
            main_model, main_weights_sha256, adapter_path_override, adapter_enabled_override
        ),
        "task_split": ",".join(sorted({t.split for t in tasks})) or "empty",
        "task_count": len(tasks),
        "task_ids_sha256": task_list_sha256(tasks),
    }

    if resume:
        if episodes_path.exists() and not identity_path.exists():
            raise ValueError(
                f"Cannot resume {output_dir}: episodes.jsonl exists without run_identity.json. "
                "Use a fresh output directory or resume=False."
            )
        if identity_path.exists():
            stored_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            diffs = [k for k, v in current_identity.items() if stored_identity.get(k) != v]
            if diffs:
                raise ValueError(
                    f"Refusing to resume {output_dir} with mismatched run identity: "
                    + "; ".join(diffs)
                )
        existing = _load_existing_episodes(episodes_path)
        for ep in existing.values():
            if ep.experiment_group != config.experiment_group:
                raise ValueError(
                    f"Refusing to resume {output_dir}: existing episode {ep.episode_id} "
                    f"belongs to {ep.experiment_group.value!r}, "
                    f"not {config.experiment_group.value!r}"
                )
        if not identity_path.exists():
            _write_json_atomic(identity_path, current_identity)
    else:
        for stale in (episodes_path, traces_path):
            if stale.exists():
                stale.unlink()
        existing = {}
        _write_json_atomic(identity_path, current_identity)

    final_by_id: dict[str, EpisodeRecord] = dict(existing)
    extracted_sft_added = 0
    extracted_sft_total = 0

    if extract_sft_path is not None and final_by_id:
        ordered_existing = [
            final_by_id[t.instance_id] for t in tasks if t.instance_id in final_by_id
        ]
        added_now, extracted_sft_total = _backfill_sft_samples(
            ordered_existing, traces_path, extract_sft_path
        )
        extracted_sft_added += added_now

    disk_stats = {
        "reclaimed_bytes": 0,
        "peak_episode_bytes": 0,
        "settled_reclaimed_count": 0,
        "fault_preserved_count": 0,
    }

    for idx, task in enumerate(tasks, 1):
        if only_instance_id is not None and task.instance_id != only_instance_id:
            continue
        prev = existing.get(task.instance_id)
        if prev is not None:
            is_fault = prev.ended_by in (ErrorCode.INFRA_ERROR, ErrorCode.DELIVERY_FAULT) or (
                prev.grade is not None and prev.grade.status in ("INFRA_ERROR", "DELIVERY_FAULT")
            )
            if not (retry_infra_on_resume and is_fault):
                continue

        episode_id = f"{effective_run_id}-{idx:03d}"
        if prev is not None:
            episode_id = f"{effective_run_id}-{idx:03d}-r{int(time.time() * 1000) % 100000}"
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
        _save_workspace_audit_artifacts(workspace, scored)

        if extract_sft_path is not None:
            _persist_teacher_turn_traces(traces_path, task, run_res)

        _append_jsonl_atomic(episodes_path, scored.model_dump_json())
        final_by_id[task.instance_id] = scored

        ep_bytes = dir_size_bytes(workspace.root)
        disk_stats["peak_episode_bytes"] = max(disk_stats["peak_episode_bytes"], ep_bytes)
        if _episode_is_settled(scored):
            if reclaim_workspaces:
                rec = reclaim_workspace_trees(workspace)
                disk_stats["reclaimed_bytes"] += rec["reclaimed_bytes"]
                disk_stats["settled_reclaimed_count"] += 1
        else:
            disk_stats["fault_preserved_count"] += 1

        if on_after_episode_persisted is not None:
            on_after_episode_persisted(scored)

        if extract_sft_path is not None:
            added_now, extracted_sft_total = _backfill_sft_samples(
                [scored], traces_path, extract_sft_path
            )
            extracted_sft_added += added_now

    ordered = [final_by_id[t.instance_id] for t in tasks if t.instance_id in final_by_id]
    if seal_results:
        seal_meta: dict[str, object] = {
            "sealed": True,
            "experiment_group": config.experiment_group.value,
            "policy_version": config.policy_version,
            "run_identity": current_identity,
            "completed": len(ordered),
            "total": len(tasks),
            "episodes_path": str(episodes_path),
            "workspace_disk_stats": disk_stats,
        }
        _write_json_atomic(output_dir / "sealed_status.json", seal_meta)
        return seal_meta

    summary = summarize_episodes(ordered, expected_task_ids=[t.instance_id for t in tasks])
    report: dict[str, object] = {
        "sealed": False,
        "experiment_group": config.experiment_group.value,
        "policy_version": config.policy_version,
        "run_identity": current_identity,
        "completed": len(ordered),
        "total": len(tasks),
        "episodes_path": str(episodes_path),
        "extracted_sft_samples": extracted_sft_total if extract_sft_path is not None else 0,
        "extracted_sft_samples_added": extracted_sft_added,
        "workspace_disk_stats": disk_stats,
        "summary": summary,
    }
    _write_json_atomic(output_dir / "summary.json", report)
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
    reclaim_workspaces: bool = True,
) -> dict[str, object]:
    """Run Stage 2 mandatory 3-item preflight: calibration, 6-task B0, temp-LoRA G=4 check."""
    import torch

    from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
    from copatch_rl.training.model_setup import prepare_sft_training, reference_weights_digest

    if not smoke_tasks:
        raise ValueError("Stage 2 preflight requires at least one smoke task")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cal_task = smoke_tasks[0]

    difficulty_counts = {
        Difficulty.EASY.value: sum(1 for t in smoke_tasks if t.difficulty == Difficulty.EASY),
        Difficulty.MEDIUM.value: sum(1 for t in smoke_tasks if t.difficulty == Difficulty.MEDIUM),
        Difficulty.HARD.value: sum(1 for t in smoke_tasks if t.difficulty == Difficulty.HARD),
    }
    stratification_ok = len(smoke_tasks) == 6 and difficulty_counts == {
        "easy": 2,
        "medium": 2,
        "hard": 2,
    }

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
    if reclaim_workspaces and empty_grade.status == "EMPTY_PATCH":
        reclaim_workspace_trees(ws_empty)

    reference_patch_present = bool(cal_task.reference_patch and cal_task.reference_patch.strip())
    gold_ok = False
    gold_status = "MISSING_REFERENCE_PATCH"
    gold_error: str | None = (
        None if reference_patch_present else "calibration task is missing reference_patch"
    )
    if reference_patch_present:
        assert cal_task.reference_patch is not None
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
            if reclaim_workspaces and gold_grade.status == "GRADED":
                reclaim_workspace_trees(ws_gold)

    item1 = {
        "instance_id": cal_task.instance_id,
        "git_history_sanitized": True,
        "empty_patch_contract_ok": empty_ok,
        "empty_patch_ok": empty_ok,
        "empty_patch_status": empty_grade.status,
        "reference_patch_present": reference_patch_present,
        "reference_patch_ok": gold_ok,
        "reference_patch_status": gold_status,
        "reference_patch_error": gold_error,
    }

    # --- Item 2: 6-task B0 health check (cold vs steady-state timing) ---
    b0_cfg = RunConfig(
        experiment_group=ExperimentGroup.B0,
        mode="hybrid" if isinstance(sub_model, (DeepSeek, CompatibleAPI)) else "local",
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
        reclaim_workspaces=reclaim_workspaces,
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
    b0_fault_count = sum(1 for ep in b0_episodes if not _episode_is_settled(ep))
    item2 = {
        "tasks_expected": len(smoke_tasks),
        "tasks_run": len(b0_episodes),
        "difficulty_counts": difficulty_counts,
        "stratification_ok": stratification_ok,
        "b0_fault_count": b0_fault_count,
        "nonzero_f2p_tasks": nonzero_f2p,
        "cold_start_episode_s": round(cold_s, 3),
        "steady_state_median_episode_s": round(steady_s, 3),
        "workspace_disk_stats": b0_report["workspace_disk_stats"],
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
        mode="hybrid" if isinstance(sub_model, (DeepSeek, CompatibleAPI)) else "local",
        policy_version="stage2-temp-preflight-do-not-reuse",
        seed=settings.model.init_seed,
    )
    gen = torch.Generator(device="cpu").manual_seed(settings.model.init_seed)
    item3_runners: list[HarnessEpisodeRunner] = []

    def _make_runner(task: TaskSpec, cfg: RunConfig, ep_id: str) -> HarnessEpisodeRunner:
        runner = HarnessEpisodeRunner(
            workspace_factory=workspace_factory,
            sub_model=sub_model,
            main_model=temp_main,
            run_id="stage2-preflight-g4",
            harness=settings.harness,
            grpo_temperature=settings.grpo.temperature,
            grpo_generator=gen,
        )
        item3_runners.append(runner)
        return runner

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

    item3_traj_path = output_dir / "item3_trajectories.jsonl"
    if item3_traj_path.exists():
        item3_traj_path.unlink()
    persist_group_trajectories(item3_traj_path, group, group_index=0)
    disk_verify = verify_persisted_trajectories(
        item3_traj_path,
        temp_model,
        tolerance=settings.grpo.on_policy_tolerance,
        group_id="stage2-g4",
    )
    for runner in item3_runners:
        runner.reclaim_settled(group, reclaim=reclaim_workspaces)

    # Verify atomic checkpoint save & reload preserves reference_digest and sampler state.
    ckpt_path = output_dir / "item3_temp_preflight.pt"
    ref_digest = reference_weights_digest(temp_model)
    saved_state = CheckpointState(global_step=0, sampler_state={"epoch": 0, "cursor": 1})
    save_checkpoint(ckpt_path, temp_model, temp_opt, identity=temp_identity, state=saved_state)
    restored_state = load_checkpoint(ckpt_path, temp_model, temp_opt, identity=temp_identity)
    ckpt_ok = restored_state == saved_state and reference_weights_digest(temp_model) == ref_digest

    est_140_groups_hours = (g4_elapsed_s * 140) / 3600.0
    turns_checked = int(disk_verify["turns_checked"])  # type: ignore[arg-type]
    max_logprob_err = float(disk_verify["max_abs_err"])  # type: ignore[arg-type]
    logprob_parity_ok = bool(disk_verify["passed"])
    item3 = {
        "group_complete": group.complete,
        "trajectories": len(group.trajectories),
        "variance_kind": variance_kind.value,
        "turns_checked": turns_checked,
        "max_old_logprob_abs_err": max_logprob_err,
        "logprob_parity_ok": logprob_parity_ok,
        "persisted_trajectories_path": str(item3_traj_path),
        "persisted_trajectory_verified": logprob_parity_ok,
        "checkpoint_roundtrip_ok": ckpt_ok,
        "group_elapsed_s": round(g4_elapsed_s, 3),
        "projected_140_groups_hours": round(est_140_groups_hours, 2),
        "projected_140_groups_cny": round(est_140_groups_hours * hourly_gpu_rate_cny, 2),
        "disposable_temp_lora_only": True,
    }

    failure_reasons: list[str] = []
    if not stratification_ok:
        failure_reasons.append(
            f"Item 2 requires 6 smoke tasks stratified 2E/2M/2H, got count={len(smoke_tasks)} "
            f"and counts={difficulty_counts}"
        )
    if not item1["empty_patch_contract_ok"]:
        failure_reasons.append(
            f"Item 1 empty-patch contract failed (status={item1['empty_patch_status']})"
        )
    if not item1["reference_patch_present"]:
        failure_reasons.append("Item 1 calibration task is missing reference_patch")
    elif not item1["reference_patch_ok"]:
        failure_reasons.append(
            f"Item 1 reference_patch calibration failed "
            f"(status={item1['reference_patch_status']}, error={item1['reference_patch_error']})"
        )
    if len(b0_episodes) != len(smoke_tasks):
        failure_reasons.append(
            f"Item 2 B0 incomplete ({len(b0_episodes)}/{len(smoke_tasks)} episodes)"
        )
    if b0_fault_count > 0:
        failure_reasons.append(
            f"Item 2 B0 encountered {b0_fault_count} INFRA_ERROR/DELIVERY_FAULT receipt(s)"
        )
    if nonzero_f2p < 1:
        failure_reasons.append(
            "Item 2 B0 produced 0 tasks with non-zero F2P passes (all-zero gate)"
        )
    if not item3["group_complete"]:
        failure_reasons.append("Item 3 G=4 temporary LoRA group did not complete")
    if not item3["logprob_parity_ok"]:
        failure_reasons.append(
            f"Item 3 logprob parity / persisted trajectory verification failed "
            f"(error={disk_verify.get('error')})"
        )
    if not item3["checkpoint_roundtrip_ok"]:
        failure_reasons.append("Item 3 checkpoint save/reload verification failed")

    report = {
        "item1_calibration": item1,
        "item2_b0_smoke": item2,
        "item3_temp_lora_g4": item3,
        "failure_reasons": failure_reasons,
        "all_engineering_checks_passed": len(failure_reasons) == 0,
    }
    _write_json_atomic(output_dir / "stage2_preflight_report.json", report)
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


def _load_dedup_metrics(path: Path) -> dict[int, dict[str, object]]:
    if not path.exists():
        return {}
    rows: dict[int, dict[str, object]] = {}
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[int(row["group_index"])] = row
    return rows


def _record_metric_row_once(
    metrics_path: Path,
    recorded_groups: dict[int, dict[str, object]],
    metric_row: dict[str, object],
) -> bool:
    group_idx = int(metric_row["group_index"])  # type: ignore[arg-type]
    if group_idx in recorded_groups:
        return False
    _append_jsonl_atomic(metrics_path, json.dumps(metric_row, ensure_ascii=False))
    recorded_groups[group_idx] = metric_row
    return True


def _serialize_checkpoint_metrics(metrics: object) -> dict[str, object]:
    return {
        "checkpoint_id": metrics.checkpoint_id,  # type: ignore[attr-defined]
        "resolved_count": metrics.resolved_count,  # type: ignore[attr-defined]
        "mean_f2p": metrics.mean_f2p,  # type: ignore[attr-defined]
        "mean_total_tokens": metrics.mean_total_tokens,  # type: ignore[attr-defined]
        "updates_completed": metrics.updates_completed,  # type: ignore[attr-defined]
        "experiment_group": metrics.experiment_group,  # type: ignore[attr-defined]
        "task_ids_sha256": metrics.task_ids_sha256,  # type: ignore[attr-defined]
        "total_tasks": metrics.total_tasks,  # type: ignore[attr-defined]
        "graded_count": metrics.graded_count,  # type: ignore[attr-defined]
        "ungraded_instance_ids": list(metrics.ungraded_instance_ids),  # type: ignore[attr-defined]
    }


def _load_dedup_dev_candidates(path: Path) -> dict[int, object]:
    from copatch_rl.training.grpo_adapter import CheckpointMetrics

    if not path.exists():
        return {}
    by_update: dict[int, object] = {}
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "ungraded_instance_ids" in row and isinstance(row["ungraded_instance_ids"], list):
                row["ungraded_instance_ids"] = tuple(str(x) for x in row["ungraded_instance_ids"])
            metrics = CheckpointMetrics(**row)
            by_update[metrics.updates_completed] = metrics
    return by_update


def run_grpo_pipeline(
    train_tasks: Sequence[TaskSpec],
    dev_tasks: Sequence[TaskSpec],
    *,
    b3_merged_path: Path | None = None,
    base_model_path: Path | None = None,
    b3_lora_path: Path | None = None,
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
    reclaim_workspaces: bool = True,
    on_after_checkpoint: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Run GRPO from an unmerged B3 adapter or a legacy merged B3 base."""
    import torch

    from copatch_rl.training.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
    from copatch_rl.training.grpo_adapter import (
        CheckpointMetrics,
        grpo_step,
        parse_dev_checkpoint_metrics,
        select_best_checkpoint,
    )
    from copatch_rl.training.model_setup import (
        parameters_digest,
        prepare_grpo_from_b3,
        prepare_grpo_from_b3_lora,
        reference_weights_digest,
    )

    if not train_tasks:
        raise ValueError("GRPO requires at least one train task")
    if any(t.split != "train" for t in train_tasks) or any(t.split != "dev" for t in dev_tasks):
        raise ValueError("Wave 4 requires split=train for training tasks and split=dev for Dev")
    if not isinstance(b3_dev_metrics, CheckpointMetrics):
        raise ValueError("b3_dev_metrics must be a CheckpointMetrics instance")

    dev_task_hash = task_list_sha256(dev_tasks)
    identity = {
        "stage": "wave4-grpo-b4",
        "train_tasks_sha256": task_list_sha256(train_tasks),
        "dev_tasks_sha256": dev_task_hash,
    }
    if b3_merged_path is not None and base_model_path is None and b3_lora_path is None:
        base_path = Path(b3_merged_path).expanduser().resolve()
        model, tokenizer, optimizer = prepare_grpo_from_b3(settings, base_path, device=device)
        identity["b3_merged_path"] = str(base_path)
    elif b3_merged_path is None and base_model_path is not None and b3_lora_path is not None:
        base_path = Path(base_model_path).expanduser().resolve()
        lora_path = Path(b3_lora_path).expanduser().resolve()
        model, tokenizer, optimizer = prepare_grpo_from_b3_lora(
            settings, base_path, lora_path, device=device
        )
        weights = lora_path / "adapter_model.safetensors"
        if not weights.is_file():
            weights = lora_path / "adapter_model.bin"
        identity.update(
            base_model_path=str(base_path),
            b3_lora_path=str(lora_path),
            b3_lora_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            b3_lora_config_sha256=hashlib.sha256(
                (lora_path / "adapter_config.json").read_bytes()
            ).hexdigest(),
        )
    else:
        raise ValueError(
            "Specify either b3_merged_path alone or both base_model_path and b3_lora_path"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "latest.pt"
    metrics_path = output_dir / "grpo_metrics.jsonl"
    dev_history_path = output_dir / "dev_checkpoints.jsonl"
    trajectories_path = output_dir / "grpo_trajectories.jsonl"

    # Preserve legacy local checkpoint identities while separating API workers.
    if isinstance(sub_model, (DeepSeek, CompatibleAPI)):
        identity["sub_model_id"] = sub_model.name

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
    disk_stats = {
        "reclaimed_bytes": 0,
        "peak_episode_bytes": 0,
        "settled_reclaimed_count": 0,
        "fault_preserved_count": 0,
    }

    recorded_metrics: dict[int, dict[str, object]] = (
        _load_dedup_metrics(metrics_path) if resume else {}
    )
    dev_candidates_by_update: dict[int, CheckpointMetrics] = (
        _load_dedup_dev_candidates(dev_history_path) if resume else {}  # type: ignore[assignment]
    )
    if not resume:
        for stale in (latest_ckpt, metrics_path, dev_history_path, trajectories_path):
            if stale.exists():
                stale.unlink()

    initial_ref_digest = reference_weights_digest(model)
    best_dir: Path | None = None
    last_metric_row_state: dict[str, object] | None = None

    def _save_latest_state(pending_dev_eval_update: int | None) -> None:
        state = CheckpointState(
            global_step=updates_completed,
            sampler_state={
                "cursor": cursor,
                "trajectory_bytes": (
                    trajectories_path.stat().st_size if trajectories_path.exists() else 0
                ),
                **counters,
                "last_metric_row": last_metric_row_state,
                "pending_dev_eval_update": pending_dev_eval_update,
            },
        )
        save_checkpoint(latest_ckpt, model, optimizer, identity=identity, state=state)

    def _run_dev_eval(update_idx: int) -> CheckpointMetrics:
        if update_idx in dev_candidates_by_update:
            return dev_candidates_by_update[update_idx]
        ckpt_id = f"b4-u{update_idx:04d}"
        eval_main = LocalQwen.from_loaded(model, tokenizer, name=ckpt_id, base_name=str(base_path))
        lora_digest = parameters_digest(
            [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        )
        weights_digest = hashlib.sha256((initial_ref_digest + lora_digest).encode()).hexdigest()
        eval_cfg = RunConfig(
            experiment_group=ExperimentGroup.B4,
            mode="hybrid" if isinstance(sub_model, (DeepSeek, CompatibleAPI)) else "local",
            policy_version=ckpt_id,
            seed=settings.model.init_seed,
        )
        eval_id = f"{ckpt_id}-{weights_digest[:16]}"
        dev_out = output_dir / "dev_evals" / eval_id
        dev_rep = run_batch_evaluation(
            dev_tasks,
            config=eval_cfg,
            workspace_factory=workspace_factory,
            sub_model=sub_model,
            main_model=eval_main,
            grade=grade,
            output_dir=dev_out,
            harness=settings.harness,
            run_id=eval_id,
            resume=resume,
            main_weights_sha256=weights_digest,
            reclaim_workspaces=reclaim_workspaces,
        )
        metrics = parse_dev_checkpoint_metrics(
            dev_rep,
            expected_group=ExperimentGroup.B4,
            expected_task_ids_sha256=dev_task_hash,
            expected_total_tasks=len(dev_tasks),
            checkpoint_id=ckpt_id,
            updates_completed=update_idx,
            require_full_coverage=False,
        )
        snap_dir = ckpt_dir / ckpt_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(snap_dir, selected_adapters=["default"])
        _append_jsonl_atomic(
            dev_history_path,
            json.dumps(_serialize_checkpoint_metrics(metrics), ensure_ascii=False),
        )
        dev_candidates_by_update[update_idx] = metrics
        return metrics

    # Recover weights, flush any post-checkpoint metric row, and execute any pending due Dev eval
    # under the EXACT restored weights BEFORE advancing to the next training group.
    if resume and latest_ckpt.exists():
        restored = load_checkpoint(latest_ckpt, model, optimizer, identity=identity)
        updates_completed = restored.global_step
        cursor = int(restored.sampler_state.get("cursor", 0))  # type: ignore[arg-type]
        offset = restored.sampler_state.get("trajectory_bytes")
        _restore_trajectory_log(
            trajectories_path, cursor, offset if isinstance(offset, int) else None
        )
        for key in list(counters):
            if key in restored.sampler_state and key != "planned_groups":
                counters[key] = int(restored.sampler_state[key])  # type: ignore[arg-type]
        raw_last_metric = restored.sampler_state.get("last_metric_row")
        if isinstance(raw_last_metric, dict) and "group_index" in raw_last_metric:
            last_metric_row_state = dict(raw_last_metric)
            _record_metric_row_once(metrics_path, recorded_metrics, last_metric_row_state)
        pending_dev = restored.sampler_state.get("pending_dev_eval_update")
        if isinstance(pending_dev, int) and pending_dev > 0 and dev_tasks:
            _run_dev_eval(pending_dev)
            _save_latest_state(pending_dev_eval_update=None)

    elif resume:
        _restore_trajectory_log(trajectories_path, 0, 0)

    while cursor < len(schedule_indices):
        task = train_tasks[schedule_indices[cursor]]
        policy_version = f"b4-u{updates_completed:04d}-g{cursor:04d}"
        live_main = LocalQwen.from_loaded(
            model, tokenizer, name=policy_version, base_name=str(base_path)
        )
        group_cfg = RunConfig(
            experiment_group=ExperimentGroup.B4,
            mode="hybrid" if isinstance(sub_model, (DeepSeek, CompatibleAPI)) else "local",
            policy_version=policy_version,
            seed=settings.model.init_seed + cursor,
        )
        group_gen = torch.Generator(device="cpu").manual_seed(
            settings.model.init_seed * 10007 + cursor
        )
        group_runners: list[HarnessEpisodeRunner] = []

        def _make_runner(t: TaskSpec, cfg: RunConfig, ep_id: str) -> HarnessEpisodeRunner:
            runner = HarnessEpisodeRunner(
                workspace_factory=workspace_factory,
                sub_model=sub_model,
                main_model=live_main,
                run_id=f"grpo-g{cursor:04d}",
                harness=settings.harness,
                grpo_temperature=settings.grpo.temperature,
                grpo_generator=group_gen,
            )
            group_runners.append(runner)
            return runner

        t0 = time.monotonic()
        adapter = TrainingAdapter(_make_runner, grade)
        group = adapter.sample_group(
            task,
            group_cfg,
            group_size=settings.grpo.group_size,
            max_infra_retries=settings.grpo.max_infra_retries,
            group_id=f"g{cursor:04d}",
        )
        persist_group_trajectories(trajectories_path, group, group_index=cursor)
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
        for runner in group_runners:
            rec = runner.reclaim_settled(group, reclaim=reclaim_workspaces)
            disk_stats["reclaimed_bytes"] += rec["reclaimed_bytes"]
            disk_stats["peak_episode_bytes"] = max(
                disk_stats["peak_episode_bytes"], rec["peak_episode_bytes"]
            )
            disk_stats["settled_reclaimed_count"] += rec["settled_reclaimed_count"]
            disk_stats["fault_preserved_count"] += rec["fault_preserved_count"]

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

        group_idx_done = cursor
        cursor += 1
        metric_row: dict[str, object] = {
            "group_index": group_idx_done,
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
        last_metric_row_state = metric_row
        dev_eval_due = bool(
            step.updated
            and dev_tasks
            and updates_completed % settings.grpo.dev_eval_every_updates == 0
        )
        _save_latest_state(pending_dev_eval_update=updates_completed if dev_eval_due else None)

        if on_after_checkpoint is not None:
            on_after_checkpoint(updates_completed, group_idx_done)

        _record_metric_row_once(metrics_path, recorded_metrics, metric_row)

        if dev_eval_due:
            _run_dev_eval(updates_completed)
            _save_latest_state(pending_dev_eval_update=None)

    # Ensure the final updated checkpoint is evaluated on Dev if not just evaluated.
    if updates_completed > 0 and dev_tasks and updates_completed not in dev_candidates_by_update:
        _run_dev_eval(updates_completed)
        if latest_ckpt.exists():
            _save_latest_state(pending_dev_eval_update=None)

    ordered_candidates = [dev_candidates_by_update[k] for k in sorted(dev_candidates_by_update)]
    selection = select_best_checkpoint(b3_dev_metrics, ordered_candidates)
    if selection.best_candidate is not None:
        best_dir = ckpt_dir / selection.best_candidate.checkpoint_id

    final_report: dict[str, object] = {
        "run_identity": identity,
        "updates_completed": updates_completed,
        "counters": counters,
        "reference_digest_verified": reference_weights_digest(model) == initial_ref_digest,
        "selection_status": selection.status,
        "blocked_reason": selection.blocked_reason,
        "pending_regrade_ids": list(selection.pending_regrade_ids),
        "beats_b3": selection.beats_b3,
        "recommended_id": selection.recommended_id,
        "best_candidate": (
            _serialize_checkpoint_metrics(selection.best_candidate)
            if selection.best_candidate is not None
            else None
        ),
        "b4_best_adapter_dir": str(best_dir) if best_dir is not None else None,
        "latest_checkpoint": str(latest_ckpt),
        "metrics_path": str(metrics_path),
        "trajectories_path": str(trajectories_path),
        "workspace_disk_stats": disk_stats,
    }
    _write_json_atomic(output_dir / "grpo_report.json", final_report)
    return final_report
