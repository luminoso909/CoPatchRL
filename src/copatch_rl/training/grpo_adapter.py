"""Multi-turn GRPO updates with L_i length normalization and zero-VRAM non-negative KL."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from peft import PeftModel
from torch import nn

from copatch_rl.contracts import (
    Difficulty,
    ExperimentGroup,
    MainGeneration,
    RunConfig,
    TaskSpec,
    Trajectory,
)
from copatch_rl.training.config import GRPOSettings
from copatch_rl.training.model_setup import reference_weights_digest, validate_optimizer
from copatch_rl.training.reward import compute_episode_reward
from copatch_rl.training.rollout import (
    GroupVarianceKind,
    RolloutGroup,
    TrainingAdapter,
    classify_group_variance,
    group_advantages,
)


@dataclass(frozen=True)
class GRPOStep:
    group: RolloutGroup
    variance_kind: GroupVarianceKind
    advantages: tuple[float, ...]
    active_tokens: int
    per_episode_active_tokens: tuple[int, ...]
    loss: float | None
    mean_kl: float | None
    grad_norm: float | None
    updated: bool
    reference_digest: str | None = None


@dataclass(frozen=True)
class CheckpointMetrics:
    checkpoint_id: str
    resolved_count: int
    mean_f2p: float
    mean_total_tokens: float
    updates_completed: int = 0
    experiment_group: str | None = None
    task_ids_sha256: str | None = None
    total_tasks: int | None = None
    graded_count: int | None = None
    ungraded_instance_ids: tuple[str, ...] = ()

    @property
    def is_full_coverage(self) -> bool:
        if self.total_tasks is None and self.graded_count is None:
            return len(self.ungraded_instance_ids) == 0
        if self.total_tasks is None or self.graded_count is None:
            return False
        return (
            self.total_tasks > 0
            and self.graded_count == self.total_tasks
            and len(self.ungraded_instance_ids) == 0
        )


@dataclass(frozen=True)
class CheckpointSelection:
    best_candidate: CheckpointMetrics | None
    beats_b3: bool
    recommended_id: str
    status: Literal[
        "selected_b4",
        "keep_b3",
        "no_updated_checkpoint",
        "incomplete_coverage",
        "task_set_mismatch",
    ]
    blocked_reason: str | None = None
    pending_regrade_ids: tuple[str, ...] = ()


def parse_dev_checkpoint_metrics(
    report: dict[str, object],
    *,
    expected_group: ExperimentGroup,
    expected_task_ids_sha256: str,
    expected_total_tasks: int,
    checkpoint_id: str = "b3",
    updates_completed: int = 0,
    require_full_coverage: bool = True,
) -> CheckpointMetrics:
    """Strictly parse and validate a Dev evaluation summary JSON (zero silent defaults)."""
    if not isinstance(report, dict):
        raise ValueError("Dev summary report must be a JSON object")
    if report.get("sealed") is True:
        raise ValueError("Cannot use a sealed report for Dev checkpoint selection")
    raw_group = report.get("experiment_group")
    if raw_group != expected_group.value:
        raise ValueError(
            f"Dev summary experiment_group mismatch: expected {expected_group.value!r}, "
            f"got {raw_group!r}"
        )

    run_identity = report.get("run_identity")
    if not isinstance(run_identity, dict) or run_identity.get("task_split") != "dev":
        raise ValueError("Dev summary requires run_identity.task_split=dev")
    if run_identity.get("experiment_group") != expected_group.value:
        raise ValueError("Dev summary run_identity.experiment_group mismatch")
    task_hash = run_identity.get("task_ids_sha256")
    if not isinstance(task_hash, str) or not task_hash:
        raise ValueError("Dev summary is missing required task_ids_sha256 (run_identity)")
    if task_hash != expected_task_ids_sha256:
        raise ValueError(
            f"Dev summary task_ids_sha256 mismatch: expected {expected_task_ids_sha256}, "
            f"got {task_hash}"
        )

    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Dev summary report is missing required 'summary' object")

    required_keys = (
        "total_tasks",
        "graded_count",
        "resolved_count",
        "mean_f2p_rate",
        "mean_total_tokens",
        "ungraded_tasks",
    )
    missing = [key for key in required_keys if key not in summary]
    if missing:
        raise ValueError(f"Dev summary is missing required field(s): {', '.join(missing)}")

    total_tasks = summary["total_tasks"]
    graded_count = summary["graded_count"]
    resolved_count = summary["resolved_count"]
    mean_f2p = summary["mean_f2p_rate"]
    mean_total_tokens = summary["mean_total_tokens"]
    raw_ungraded = summary["ungraded_tasks"]

    if (
        type(total_tasks) is not int
        or type(graded_count) is not int
        or type(resolved_count) is not int
    ):
        raise ValueError("Dev summary task/graded/resolved counts must be integers")
    if (
        type(mean_f2p) not in (int, float)
        or not math.isfinite(float(mean_f2p))
        or type(mean_total_tokens) not in (int, float)
        or not math.isfinite(float(mean_total_tokens))
    ):
        raise ValueError("Dev summary mean_f2p_rate and mean_total_tokens must be finite numbers")
    if not isinstance(raw_ungraded, list):
        raise ValueError("Dev summary ungraded_tasks must be a list")
    if total_tasks != expected_total_tasks:
        raise ValueError(
            f"Dev summary total_tasks mismatch: expected {expected_total_tasks}, got {total_tasks}"
        )
    if graded_count < 0 or graded_count > total_tasks or resolved_count < 0:
        raise ValueError("Dev summary counts are out of valid bounds")

    ungraded_ids: list[str] = []
    for entry in raw_ungraded:
        if isinstance(entry, dict) and isinstance(entry.get("instance_id"), str):
            ungraded_ids.append(entry["instance_id"])
        elif isinstance(entry, str):
            ungraded_ids.append(entry)
    ungraded_tuple = tuple(ungraded_ids)

    metrics = CheckpointMetrics(
        checkpoint_id=checkpoint_id,
        resolved_count=resolved_count,
        mean_f2p=float(mean_f2p),
        mean_total_tokens=float(mean_total_tokens),
        updates_completed=updates_completed,
        experiment_group=expected_group.value,
        task_ids_sha256=task_hash,
        total_tasks=total_tasks,
        graded_count=graded_count,
        ungraded_instance_ids=ungraded_tuple,
    )
    if require_full_coverage and not metrics.is_full_coverage:
        pending_str = ", ".join(ungraded_tuple) if ungraded_tuple else "(unknown IDs)"
        raise ValueError(
            f"Dev summary for {checkpoint_id} has incomplete valid-grade coverage "
            f"({graded_count}/{total_tasks}); pending re-grade tasks: {pending_str}"
        )
    return metrics


def _validate_sampling_params(turn: MainGeneration) -> float:
    """Enforce untruncated full-vocab sampling parameters (top_p=1.0, top_k=0, no thinking)."""
    params = turn.generation_params
    temperature = params.get("temperature")
    if (
        params.get("grpo_eligible") is not True
        or params.get("do_sample") is not True
        or params.get("enable_thinking") is not False
        or params.get("logprob_convention") != "behavior_temperature_full_vocab"
        or params.get("old_logprob_source") == "aligned_full_sequence_post_sample"
        or type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or temperature <= 0
        or type(params.get("top_p")) not in (int, float)
        or params["top_p"] != 1.0
        or type(params.get("top_k")) is not int
        or params["top_k"] != 0
    ):
        raise ValueError(
            "GRPO requires untruncated sampled logprobs: "
            "do_sample=True, temperature>0, top_p=1.0, top_k=0, enable_thinking=False"
        )
    return float(temperature)


def _causal_window(
    model: nn.Module,
    prefix: tuple[int, ...],
    previous: tuple[int, ...],
    horizon: int,
) -> torch.Tensor:
    """Right-fill unused future positions so sampling and replay use the same BF16 kernels."""
    if type(horizon) is not int or not 0 <= len(previous) < horizon:
        raise ValueError("Invalid GRPO sampling horizon")
    if len(prefix) + horizon > model.config.max_position_embeddings:
        raise ValueError("Sampling budget exceeds Main context")
    device = model.get_input_embeddings().weight.device
    ids = prefix + previous + (0,) * (horizon - 1 - len(previous))
    return torch.tensor([ids], dtype=torch.long, device=device)


def sample_main_turn(
    model: nn.Module,
    input_ids: tuple[int, ...],
    *,
    turn: Literal[1, 2, 3],
    max_tokens: int,
    temperature: float,
    generator: torch.Generator | None,
    stop_ids: set[int] | None = None,
) -> MainGeneration:
    """Draw tokens and record their logprobs directly from the full-vocabulary policy."""
    if not input_ids or max_tokens < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Sampling needs a prefix, positive token budget and finite temperature")
    tokens = _causal_window(model, input_ids, (), max_tokens)
    if stop_ids is None:
        eos = model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    generated: list[int] = []
    old_logprobs: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for pos in range(max_tokens):
                # The causal mask hides every future/filler token. Exclude prompt logits
                # from the vocabulary projection both here and in teacher-forced replay.
                scores = model(input_ids=tokens, logits_to_keep=max_tokens, use_cache=False).logits
                logprobs = torch.log_softmax(scores[0, pos].float() / temperature, dim=-1)
                del scores
                probs = logprobs.exp()
                if generator is not None:
                    probs = probs.to(generator.device)
                token = int(torch.multinomial(probs, 1, generator=generator).item())
                generated.append(token)
                old_logprobs.append(float(logprobs[token].item()))
                if token in stop_ids or pos + 1 == max_tokens:
                    break
                tokens[0, len(input_ids) + pos] = token
    finally:
        model.train(was_training)

    return MainGeneration(
        turn=turn,
        input_ids=input_ids,
        generated_ids=tuple(generated),
        old_logprobs=tuple(old_logprobs),
        loss_mask=(True,) * len(generated),
        generation_params={
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": 0,
            "do_sample": True,
            "enable_thinking": False,
            "grpo_eligible": True,
            "logprob_convention": "behavior_temperature_full_vocab",
            "old_logprob_source": "sampling_step",
            "sampling_horizon": max_tokens,
        },
    )


def main_logprobs(model: nn.Module, turn: MainGeneration) -> torch.Tensor:
    """Teacher-force the actual prefix at each sampled position in one causal forward."""
    temperature = _validate_sampling_params(turn)
    n = len(turn.generated_ids)
    horizon = turn.generation_params.get("sampling_horizon", n)
    tokens = _causal_window(model, turn.input_ids, turn.generated_ids[:-1], horizon)
    mask = torch.tensor(turn.loss_mask, dtype=torch.bool, device=tokens.device)
    logits = model(input_ids=tokens, logits_to_keep=horizon, use_cache=False).logits
    scores = logits[0, :n][mask].float() / temperature
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite Main logits at an active token")
    target = tokens.new_tensor(turn.generated_ids)[mask].unsqueeze(1)
    return torch.log_softmax(scores, dim=-1).gather(1, target).squeeze(1)


@torch.no_grad()
def ref_main_logprobs(model: PeftModel, turn: MainGeneration) -> torch.Tensor:
    """Score with the frozen B3 LoRA, or the frozen merged base in legacy runs."""
    if "b3_ref" not in model.peft_config:
        with model.disable_adapter():
            return main_logprobs(model, turn)

    previous = model.active_adapter
    try:
        # PEFT makes the active adapter trainable unless inference_mode is explicit.
        model.set_adapter("b3_ref", inference_mode=True)
        return main_logprobs(model, turn)
    finally:
        model.set_adapter(previous, inference_mode=previous == "b3_ref")


def schulman_kl(current_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """Non-negative KL estimator: r_ref - log(r_ref) - 1 >= 0, where r_ref = pi_ref / pi_theta."""
    log_r = ref_logprobs.detach() - current_logprobs
    kl = torch.exp(log_r) - log_r - 1.0
    return torch.clamp_min(kl, 0.0)


def _validate_group(
    group: RolloutGroup,
    difficulty: Difficulty,
    completion_budget: int,
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    traces = group.trajectories
    first = traces[0]
    expected = (
        first.episode.instance_id,
        first.episode.policy_version,
        first.base_commit,
        first.env_seed,
    )
    seen: set[str] = set()
    revisions = dict(first.episode.model_revisions)
    rewards: list[float] = []
    per_episode_tokens: list[int] = []

    for trace in traces:
        episode = trace.episode
        if (
            episode.instance_id,
            episode.policy_version,
            trace.base_commit,
            trace.env_seed,
        ) != expected or episode.group_id != group.group_id:
            raise ValueError("GRPO group mixes tasks, commits, environments, or old policies")
        for role, revision in episode.model_revisions.items():
            if revisions.setdefault(role, revision) != revision:
                raise ValueError("GRPO group mixes model revisions for a role")
        if episode.episode_id in seen:
            raise ValueError("GRPO group reuses an episode")
        seen.add(episode.episode_id)
        if episode.grade is None or episode.reward is None:
            raise ValueError("GRPO requires a graded episode with finite reward")
        expected_breakdown = compute_episode_reward(episode.turns, episode.grade, difficulty)
        if (
            expected_breakdown is None
            or not math.isfinite(episode.reward)
            or abs(expected_breakdown.total - episode.reward) > 1e-6
        ):
            raise ValueError("GRPO reward differs from the v3 monotonic reward formula")
        rewards.append(episode.reward)

        turn_nums = [turn.turn for turn in trace.main_generations]
        if turn_nums != sorted(set(turn_nums)):
            raise ValueError("Main generation turns must be ordered and unique")
        if episode.turns and tuple(turn_nums) != tuple(item.turn for item in episode.turns):
            raise ValueError("Main generation turns must align with recorded episode turns")
        episode_tokens = sum(sum(turn.loss_mask) for turn in trace.main_generations)
        if not 0 < episode_tokens <= completion_budget:
            raise ValueError(
                "Episode active tokens must be within the configured completion budget"
            )
        per_episode_tokens.append(episode_tokens)
        for turn in trace.main_generations:
            _validate_sampling_params(turn)

    return tuple(rewards), tuple(per_episode_tokens)


def _backward_episode(
    model: PeftModel,
    trace: Trajectory,
    advantage: float,
    *,
    group_size: int,
    episode_active_tokens: int,
    clip_epsilon: float,
    kl_beta: float,
    on_policy_tolerance: float,
) -> tuple[float, float]:
    """Accumulate gradients for one episode normalized by G * L_i (v3 Section 6.3.3)."""
    normalizer = group_size * episode_active_tokens
    episode_loss = 0.0
    episode_kl_sum = 0.0

    for turn in trace.main_generations:
        if not any(turn.loss_mask):
            continue
        current = main_logprobs(model, turn)
        old = current.new_tensor(
            [value for value, keep in zip(turn.old_logprobs, turn.loss_mask, strict=True) if keep]
        )
        if not torch.allclose(current.detach(), old, rtol=0.0, atol=on_policy_tolerance):
            raise ValueError("Old logprobs do not match the current sampling policy and prefix")
        ref = ref_main_logprobs(model, turn)
        kl = schulman_kl(current, ref)

        ratio = (current - old).exp()
        clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
        surrogate = -torch.minimum(ratio * advantage, clipped * advantage)
        objective = (surrogate + kl_beta * kl).sum() / normalizer
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite GRPO loss")
        objective.backward()
        episode_loss += float(objective.detach())
        episode_kl_sum += float(kl.detach().sum())

    return episode_loss, episode_kl_sum / episode_active_tokens


def grpo_step(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    group: RolloutGroup,
    *,
    difficulty: Difficulty,
    completion_budget: int,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
    on_policy_tolerance: float = 1e-3,
) -> GRPOStep:
    """Perform one GRPO update on a fresh G=4 group with L_i normalization and non-negative KL."""
    parameters = validate_optimizer(model, optimizer)
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in (0, 1)")
    if not math.isfinite(kl_beta) or kl_beta < 0:
        raise ValueError("kl_beta must be finite and nonnegative")
    if not math.isfinite(on_policy_tolerance) or on_policy_tolerance <= 0:
        raise ValueError("on_policy_tolerance must be finite and positive")
    if type(completion_budget) is not int or completion_budget <= 0:
        raise ValueError("completion_budget must be a positive integer")
    if group.group_size != 4:
        raise ValueError("Project GRPO requires four trajectories per group")

    optimizer.zero_grad(set_to_none=True)
    variance_kind = classify_group_variance(group)
    ref_digest_before = reference_weights_digest(model)

    if not group.complete:
        return GRPOStep(
            group=group,
            variance_kind=GroupVarianceKind.INCOMPLETE,
            advantages=(),
            active_tokens=0,
            per_episode_active_tokens=(),
            loss=None,
            mean_kl=None,
            grad_norm=None,
            updated=False,
            reference_digest=ref_digest_before,
        )

    rewards, per_episode_tokens = _validate_group(group, difficulty, completion_budget)
    advantages = group_advantages(rewards)
    active_tokens = sum(per_episode_tokens)
    if not any(advantages):
        return GRPOStep(
            group=group,
            variance_kind=GroupVarianceKind.HOMOGENEOUS,
            advantages=advantages,
            active_tokens=active_tokens,
            per_episode_active_tokens=per_episode_tokens,
            loss=None,
            mean_kl=None,
            grad_norm=None,
            updated=False,
            reference_digest=ref_digest_before,
        )

    was_training = model.training
    model.eval()
    try:
        total_loss = 0.0
        kl_values: list[float] = []
        for trace, advantage, ep_tokens in zip(
            group.trajectories, advantages, per_episode_tokens, strict=True
        ):
            ep_loss, ep_kl = _backward_episode(
                model,
                trace,
                advantage,
                group_size=group.group_size,
                episode_active_tokens=ep_tokens,
                clip_epsilon=clip_epsilon,
                kl_beta=kl_beta,
                on_policy_tolerance=on_policy_tolerance,
            )
            total_loss += ep_loss
            kl_values.append(ep_kl)

        grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not grads or any(not torch.isfinite(grad).all() for grad in grads):
            raise ValueError("GRPO did not produce finite Main LoRA gradients")
        grad_norm = math.sqrt(sum(float(grad.detach().float().pow(2).sum()) for grad in grads))
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)

    ref_digest_after = reference_weights_digest(model)
    if ref_digest_after != ref_digest_before:
        raise RuntimeError("Frozen reference policy pi_ref weights changed during GRPO update")

    mean_kl = math.fsum(kl_values) / len(kl_values)
    return GRPOStep(
        group=group,
        variance_kind=variance_kind,
        advantages=advantages,
        active_tokens=active_tokens,
        per_episode_active_tokens=per_episode_tokens,
        loss=total_loss,
        mean_kl=mean_kl,
        grad_norm=grad_norm,
        updated=True,
        reference_digest=ref_digest_after,
    )


def sample_and_update(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    adapter: TrainingAdapter,
    task: TaskSpec,
    config: RunConfig,
    *,
    settings: GRPOSettings,
    group_id: str | None = None,
    before_update: Callable[[RolloutGroup], None] | None = None,
) -> GRPOStep:
    """Sample a complete G=4 group under frozen weights, then execute one GRPO update."""
    validate_optimizer(model, optimizer)
    group = adapter.sample_group(
        task,
        config,
        group_id=group_id,
        group_size=settings.group_size,
        max_infra_retries=settings.max_infra_retries,
    )
    if before_update is not None:
        before_update(group)
    for trace in group.trajectories:
        for turn in trace.main_generations:
            if _validate_sampling_params(turn) != settings.temperature:
                raise ValueError("Sampler temperature differs from the run configuration")
    return grpo_step(
        model,
        optimizer,
        group,
        difficulty=task.difficulty,
        completion_budget=settings.completion_budget,
        clip_epsilon=settings.clip_epsilon,
        kl_beta=settings.kl_beta,
        on_policy_tolerance=settings.on_policy_tolerance,
    )


def select_best_checkpoint(
    b3_metrics: CheckpointMetrics,
    candidates: Sequence[CheckpointMetrics],
) -> CheckpointSelection:
    """Select B4 from updated checkpoints by (resolved, mean_f2p, -mean_total_tokens) vs B3.

    Refuses automatic selection if B3 or any updated candidate has incomplete valid-grade
    coverage or mismatched frozen Dev task sets.
    """
    if not b3_metrics.is_full_coverage:
        return CheckpointSelection(
            best_candidate=None,
            beats_b3=False,
            recommended_id=b3_metrics.checkpoint_id,
            status="incomplete_coverage",
            blocked_reason=(
                f"Baseline {b3_metrics.checkpoint_id} has incomplete Dev coverage "
                f"({b3_metrics.graded_count}/{b3_metrics.total_tasks})"
            ),
            pending_regrade_ids=b3_metrics.ungraded_instance_ids,
        )

    updated_only = [item for item in candidates if item.updates_completed > 0]
    if not updated_only:
        return CheckpointSelection(
            best_candidate=None,
            beats_b3=False,
            recommended_id=b3_metrics.checkpoint_id,
            status="no_updated_checkpoint",
        )

    # Verify frozen Dev task set identity matches across B3 and all updated candidates.
    for item in updated_only:
        if (
            b3_metrics.task_ids_sha256 is not None or item.task_ids_sha256 is not None
        ) and item.task_ids_sha256 != b3_metrics.task_ids_sha256:
            return CheckpointSelection(
                best_candidate=None,
                beats_b3=False,
                recommended_id=b3_metrics.checkpoint_id,
                status="task_set_mismatch",
                blocked_reason=(
                    f"Candidate {item.checkpoint_id} task_ids_sha256 ({item.task_ids_sha256}) "
                    f"differs from baseline {b3_metrics.checkpoint_id} "
                    f"({b3_metrics.task_ids_sha256})"
                ),
            )
        if (
            b3_metrics.total_tasks is not None
            and item.total_tasks is not None
            and item.total_tasks != b3_metrics.total_tasks
        ):
            return CheckpointSelection(
                best_candidate=None,
                beats_b3=False,
                recommended_id=b3_metrics.checkpoint_id,
                status="task_set_mismatch",
                blocked_reason=(
                    f"Candidate {item.checkpoint_id} total_tasks ({item.total_tasks}) "
                    f"differs from baseline ({b3_metrics.total_tasks})"
                ),
            )

    # Refuse automatic selection if any updated candidate lacks 100% valid-grade coverage.
    incomplete = [item for item in updated_only if not item.is_full_coverage]
    if incomplete:
        pending_ids: list[str] = []
        for item in incomplete:
            for tid in item.ungraded_instance_ids:
                if tid not in pending_ids:
                    pending_ids.append(tid)
        details = ", ".join(
            f"{item.checkpoint_id}({item.graded_count}/{item.total_tasks})" for item in incomplete
        )
        return CheckpointSelection(
            best_candidate=None,
            beats_b3=False,
            recommended_id=b3_metrics.checkpoint_id,
            status="incomplete_coverage",
            blocked_reason=f"Incomplete Dev coverage on candidate checkpoint(s): {details}",
            pending_regrade_ids=tuple(pending_ids),
        )

    def _rank_key(item: CheckpointMetrics) -> tuple[int, float, float]:
        return (item.resolved_count, item.mean_f2p, -item.mean_total_tokens)

    best = max(updated_only, key=_rank_key)
    beats_b3 = _rank_key(best) > _rank_key(b3_metrics)
    return CheckpointSelection(
        best_candidate=best,
        beats_b3=beats_b3,
        recommended_id=best.checkpoint_id if beats_b3 else b3_metrics.checkpoint_id,
        status="selected_b4" if beats_b3 else "keep_b3",
    )
