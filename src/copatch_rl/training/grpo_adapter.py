"""Multi-turn GRPO updates with L_i length normalization and zero-VRAM non-negative KL."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from peft import PeftModel
from torch import nn

from copatch_rl.contracts import Difficulty, MainGeneration, RunConfig, TaskSpec, Trajectory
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


@dataclass(frozen=True)
class CheckpointSelection:
    best_candidate: CheckpointMetrics | None
    beats_b3: bool
    recommended_id: str
    status: Literal["selected_b4", "keep_b3", "no_updated_checkpoint"]


def _validate_sampling_params(turn: MainGeneration) -> float:
    """Enforce untruncated full-vocab sampling parameters (top_p=1.0, top_k=0, no thinking)."""
    params = turn.generation_params
    temperature = params.get("temperature")
    if (
        params.get("grpo_eligible") is not True
        or params.get("do_sample") is not True
        or params.get("enable_thinking") is not False
        or params.get("logprob_convention") != "behavior_temperature_full_vocab"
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


def sample_main_turn(
    model: PeftModel,
    input_ids: tuple[int, ...],
    *,
    turn: Literal[1, 2, 3],
    max_tokens: int,
    temperature: float,
    generator: torch.Generator,
) -> MainGeneration:
    """Sample one Main turn with full-vocab temperature sampling (top_p=1.0, top_k=0)."""
    if not input_ids or max_tokens < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Sampling needs a prefix, positive token budget and finite temperature")
    if len(input_ids) + max_tokens > model.config.max_position_embeddings:
        raise ValueError("Sampling budget exceeds Main context")
    device = model.get_input_embeddings().weight.device
    sequence = torch.tensor([input_ids], dtype=torch.long, device=device)
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    generated: list[int] = []
    old: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_tokens):
                logits = model(input_ids=sequence, use_cache=False).logits[0, -1].float()
                logprobs = torch.log_softmax(logits / temperature, dim=-1)
                probs = logprobs.exp().to(generator.device)
                token = int(torch.multinomial(probs, 1, generator=generator).item())
                generated.append(token)
                old.append(float(logprobs[token].item()))
                if token in stop:
                    break
                sequence = torch.cat((sequence, sequence.new_tensor([[token]])), dim=1)
    finally:
        model.train(was_training)
    return MainGeneration(
        turn=turn,
        input_ids=input_ids,
        generated_ids=tuple(generated),
        old_logprobs=tuple(old),
        loss_mask=(True,) * len(generated),
        generation_params={
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": 0,
            "do_sample": True,
            "enable_thinking": False,
            "grpo_eligible": True,
            "logprob_convention": "behavior_temperature_full_vocab",
        },
    )


def main_logprobs(model: nn.Module, turn: MainGeneration) -> torch.Tensor:
    """Recompute active Main token logprobs with the exact untruncated sampling distribution."""
    temperature = _validate_sampling_params(turn)
    device = model.get_input_embeddings().weight.device
    tokens = torch.tensor([turn.input_ids + turn.generated_ids], device=device)
    mask = torch.tensor(turn.loss_mask, dtype=torch.bool, device=device)
    logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits
    start = len(turn.input_ids) - 1
    scores = logits[0, start:-1][mask].float() / temperature
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite Main logits at an active token")
    target = tokens[0, start + 1 :][mask].unsqueeze(1)
    return torch.log_softmax(scores, dim=-1).gather(1, target).squeeze(1)


def ref_main_logprobs(model: PeftModel, turn: MainGeneration) -> torch.Tensor:
    """Compute frozen reference policy pi_ref logprobs via disable_adapter() (0 GB extra VRAM)."""
    with torch.no_grad(), model.disable_adapter():
        return main_logprobs(model, turn)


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
    """Select B4 from updated checkpoints by (resolved, mean_f2p, -mean_total_tokens) vs B3."""
    updated_only = [item for item in candidates if item.updates_completed > 0]
    if not updated_only:
        return CheckpointSelection(
            best_candidate=None,
            beats_b3=False,
            recommended_id=b3_metrics.checkpoint_id,
            status="no_updated_checkpoint",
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
