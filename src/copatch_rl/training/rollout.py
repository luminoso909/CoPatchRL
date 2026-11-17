"""Collect independent terminal episodes before computing group advantages."""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from copatch_rl.contracts import EpisodeRecord, RunConfig, TaskSpec, Trajectory
from copatch_rl.training.reward import Grade, reward_episode


class EpisodeRunner(Protocol):
    def run_episode(
        self, task: TaskSpec, config: RunConfig, *, episode_id: str, group_id: str
    ) -> EpisodeRecord: ...

    def trajectory(self, episode_id: str, *, for_grpo: bool = True) -> Trajectory: ...


@dataclass(frozen=True)
class RolloutAttempt:
    episode: EpisodeRecord
    trace_error: str | None = None


@dataclass(frozen=True)
class RolloutGroup:
    group_id: str
    group_size: int
    attempts: tuple[RolloutAttempt, ...]
    trajectories: tuple[Trajectory, ...]

    @property
    def complete(self) -> bool:
        return self.group_size == len(self.trajectories)


def group_advantages(rewards: tuple[float, ...], epsilon: float = 1e-8) -> tuple[float, ...]:
    if len(rewards) < 2 or any(not math.isfinite(reward) for reward in rewards):
        raise ValueError("A group needs at least two finite rewards")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    mean = math.fsum(rewards) / len(rewards)
    centered = tuple(reward - mean for reward in rewards)
    deviation = math.sqrt(math.fsum(delta**2 for delta in centered) / len(rewards))
    return tuple(delta / (deviation + epsilon) for delta in centered)


class TrainingAdapter:
    def __init__(
        self, make_runner: Callable[[TaskSpec, RunConfig, str], EpisodeRunner], grade: Grade
    ):
        self._make_runner = make_runner
        self._grade = grade

    def sample_group(
        self,
        task: TaskSpec,
        config: RunConfig,
        *,
        group_size: int = 4,
        max_infra_retries: int = 1,
        group_id: str | None = None,
    ) -> RolloutGroup:
        """Sample serially using a new Runner and independent workspace each attempt.

        The caller holds the sampling policy weights fixed for this synchronous call.
        Episode IDs separate sampling streams while RunConfig.seed fixes the environment.
        Supply a unique stable group_id when resuming a deterministic sampling schedule.
        """
        if task.split != "train" or config.mode != "local":
            raise ValueError("GRPO sampling requires a Local Train task")
        if type(group_size) is not int or group_size < 2:
            raise ValueError("group_size must be an integer of at least two")
        if type(max_infra_retries) is not int or max_infra_retries < 0:
            raise ValueError("max_infra_retries must be a nonnegative integer")
        group_id = uuid4().hex if group_id is None else group_id
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", group_id):
            raise ValueError("Invalid rollout group_id")
        attempts: list[RolloutAttempt] = []
        trajectories: list[Trajectory] = []
        for index in range(group_size):
            for retry in range(max_infra_retries + 1):
                episode_id = f"{group_id}-{index}-{retry}"
                runner = self._make_runner(task, config, episode_id)
                record = runner.run_episode(task, config, episode_id=episode_id, group_id=group_id)
                if (
                    record.task_id,
                    record.policy_version,
                    record.episode_id,
                    record.group_id,
                ) != (task.task_id, config.policy_version, episode_id, group_id):
                    raise ValueError("Harness episode identity does not match its rollout request")
                scored = reward_episode(record, self._grade)
                if scored.reward is None:
                    attempts.append(RolloutAttempt(scored))
                    continue
                try:
                    trace = runner.trajectory(episode_id, for_grpo=True)
                except ValueError:
                    # B rejects missing, incomplete and synthetic real traces at export.
                    # Retain the scored episode, without backfilling sampled token events.
                    attempts.append(RolloutAttempt(scored, "training trace unavailable"))
                    break
                if (
                    trace.episode != record
                    or trace.initial_snapshot != task.initial_snapshot
                    or trace.env_seed != config.seed
                ):
                    raise ValueError("Harness trajectory does not match the recorded episode")
                attempts.append(RolloutAttempt(scored))
                trajectories.append(trace.model_copy(update={"episode": scored}))
                break
        return RolloutGroup(group_id, group_size, tuple(attempts), tuple(trajectories))
