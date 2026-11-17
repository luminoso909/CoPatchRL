"""GRPO updates over the exact per-turn Main sampling prefixes."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from peft import PeftModel
from torch import nn

from copatch_rl.contracts import MainGeneration, RunConfig, TaskSpec, Trajectory
from copatch_rl.training.config import GRPOSettings
from copatch_rl.training.model_setup import validate_optimizer
from copatch_rl.training.rollout import RolloutGroup, TrainingAdapter, group_advantages


@dataclass(frozen=True)
class GRPOStep:
    group: RolloutGroup
    advantages: tuple[float, ...]
    active_tokens: int
    loss: float | None


def _temperature(turn: MainGeneration) -> float:
    params = turn.generation_params
    temperature = params.get("temperature")
    if (
        params.get("grpo_eligible") is not True
        or params.get("do_sample") is not True
        or params.get("logprob_convention") != "behavior_temperature_top_p"
        or type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or temperature <= 0
        or type(params.get("top_p")) not in (int, float)
        or params["top_p"] != 1.0
    ):
        raise ValueError("GRPO requires sampled logprobs with a finite temperature and top_p=1")
    return float(temperature)


def main_logprobs(model: nn.Module, turn: MainGeneration) -> torch.Tensor:
    """Recompute active token logprobs with the sampler's temperature and causal offset."""
    temperature = _temperature(turn)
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


def _validate_group(group: RolloutGroup, completion_budget: int) -> tuple[tuple[float, ...], int]:
    traces = group.trajectories
    first = traces[0]
    expected = (
        first.episode.task_id,
        first.episode.policy_version,
        first.initial_snapshot,
        first.env_seed,
    )
    seen: set[str] = set()
    revisions = dict(first.episode.model_revisions)
    rewards: list[float] = []
    active_tokens = 0
    for trace in traces:
        episode = trace.episode
        if (
            episode.task_id,
            episode.policy_version,
            trace.initial_snapshot,
            trace.env_seed,
        ) != expected or episode.group_id != group.group_id:
            raise ValueError("GRPO group mixes tasks, environments or old policies")
        for role, revision in episode.model_revisions.items():
            if revisions.setdefault(role, revision) != revision:
                raise ValueError("GRPO group mixes model revisions for a role")
        if episode.episode_id in seen:
            raise ValueError("GRPO group reuses an episode")
        seen.add(episode.episode_id)
        if episode.reward is None or episode.reward not in (0.0, 1.0):
            raise ValueError("GRPO requires an independently resolved binary reward per episode")
        rewards.append(episode.reward)
        steps = [turn.main_step for turn in trace.main_generations]
        if steps != sorted(set(steps)):
            raise ValueError("Main generation steps must be ordered and unique")
        episode_tokens = sum(sum(turn.loss_mask) for turn in trace.main_generations)
        if not 0 < episode_tokens <= completion_budget:
            raise ValueError(
                "Episode active tokens must be within the configured completion budget"
            )
        active_tokens += episode_tokens
        for turn in trace.main_generations:
            _temperature(turn)
    return tuple(rewards), active_tokens


def _backward_episode(
    model: nn.Module,
    trace: Trajectory,
    advantage: float,
    clip_epsilon: float,
    normalizer: int,
    on_policy_tolerance: float,
) -> float:
    loss = 0.0
    for turn in trace.main_generations:
        if not any(turn.loss_mask):
            continue
        current = main_logprobs(model, turn)
        old = current.new_tensor(
            [value for value, keep in zip(turn.old_logprobs, turn.loss_mask, strict=True) if keep]
        )
        if not torch.allclose(current.detach(), old, rtol=0, atol=on_policy_tolerance):
            raise ValueError("Old logprobs do not match the current sampling policy and prefix")
        ratio = (current - old).exp()
        clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
        objective = -torch.minimum(ratio * advantage, clipped * advantage).sum() / normalizer
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite GRPO loss")
        objective.backward()
        loss += float(objective.detach())
    return loss


def grpo_step(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    group: RolloutGroup,
    *,
    completion_budget: int,
    clip_epsilon: float = 0.2,
    on_policy_tolerance: float = 1e-3,
) -> GRPOStep:
    """Perform one update per fresh group, without a KL penalty or replay epochs."""
    parameters = validate_optimizer(model, optimizer)
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in (0, 1)")
    if not math.isfinite(on_policy_tolerance) or on_policy_tolerance <= 0:
        raise ValueError("on_policy_tolerance must be finite and positive")
    if type(completion_budget) is not int or completion_budget <= 0:
        raise ValueError("completion_budget must be a positive integer")
    optimizer.zero_grad(set_to_none=True)
    if not group.complete:
        return GRPOStep(group, (), 0, None)
    rewards, active_tokens = _validate_group(group, completion_budget)
    advantages = group_advantages(rewards)
    if not any(advantages):
        return GRPOStep(group, advantages, active_tokens, None)
    was_training = model.training
    model.eval()
    try:
        loss = sum(
            _backward_episode(
                model,
                trace,
                advantage,
                clip_epsilon,
                group.group_size * completion_budget,
                on_policy_tolerance,
            )
            for trace, advantage in zip(group.trajectories, advantages, strict=True)
        )
        grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not grads or any(not torch.isfinite(grad).all() for grad in grads):
            raise ValueError("GRPO did not produce finite Main LoRA gradients")
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)
    return GRPOStep(group, advantages, active_tokens, loss)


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
    """Collect all episodes before touching the shared Main adapter weights."""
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
            if _temperature(turn) != settings.temperature:
                raise ValueError("Sampler temperature differs from the run configuration")
    return grpo_step(
        model,
        optimizer,
        group,
        completion_budget=settings.completion_budget,
        clip_epsilon=settings.clip_epsilon,
    )
