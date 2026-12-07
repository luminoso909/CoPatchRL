"""Collect independent G=4 terminal rollouts with fault isolation and variance classification."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import uuid4

from copatch_rl.contracts import (
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    RunConfig,
    TaskSpec,
    Trajectory,
)
from copatch_rl.training.reward import Grade, reward_episode


class GroupVarianceKind(StrEnum):
    """Distinguish groups by official code-score variance vs auxiliary-only vs homogeneous."""

    CODE_SCORE_DIFF = "code_score_diff"
    AUX_ONLY_DIFF = "aux_only_diff"
    HOMOGENEOUS = "homogeneous"
    INCOMPLETE = "incomplete"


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
    if deviation == 0.0:
        return (0.0,) * len(rewards)
    return tuple(delta / (deviation + epsilon) for delta in centered)


def classify_group_variance(group: RolloutGroup) -> GroupVarianceKind:
    """Classify a rollout group into code-diff, auxiliary-only-diff, homogeneous, or incomplete."""
    if not group.complete:
        return GroupVarianceKind.INCOMPLETE
    totals = [trace.episode.reward for trace in group.trajectories]
    if any(reward is None for reward in totals):
        return GroupVarianceKind.INCOMPLETE
    if len(set(totals)) <= 1:
        return GroupVarianceKind.HOMOGENEOUS
    code_scores = [
        trace.episode.reward_breakdown.r_code
        for trace in group.trajectories
        if trace.episode.reward_breakdown is not None
    ]
    if len(code_scores) == len(group.trajectories) and len(set(code_scores)) > 1:
        return GroupVarianceKind.CODE_SCORE_DIFF
    return GroupVarianceKind.AUX_ONLY_DIFF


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
        """Sample G=4 independent trajectories with strict delivery/infra fault isolation."""
        # mode selects the frozen workers; Stage 2 and Wave 4 supply the local trainable Main.
        if task.split != "train" or config.experiment_group != ExperimentGroup.B4:
            raise ValueError("GRPO sampling requires a B4 Train task")
        if type(group_size) is not int or group_size != 4:
            raise ValueError("Project GRPO requires four trajectories per group")
        if type(max_infra_retries) is not int or max_infra_retries < 0:
            raise ValueError("max_infra_retries must be a nonnegative integer")
        group_id = uuid4().hex if group_id is None else group_id
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", group_id):
            raise ValueError("Invalid rollout group_id")

        attempts: list[RolloutAttempt] = []
        trajectories: list[Trajectory] = []
        for index in range(group_size):
            record: EpisodeRecord | None = None
            runner: EpisodeRunner | None = None
            episode_id = ""
            for retry in range(max_infra_retries + 1):
                # Re-run episode if no verified patch exists yet; on grader outage, re-grade the
                # exact same verified patch and sampling tokens.
                needs_rerun = (
                    record is None
                    or record.ended_by in (ErrorCode.DELIVERY_FAULT, ErrorCode.INFRA_ERROR)
                    or record.patch is None
                    or not record.patch.apply_verified
                )
                if needs_rerun:
                    episode_id = f"{group_id}-{index}-{retry}"
                    runner = self._make_runner(task, config, episode_id)
                    record = runner.run_episode(
                        task, config, episode_id=episode_id, group_id=group_id
                    )
                    if (
                        record.instance_id,
                        record.policy_version,
                        record.episode_id,
                        record.group_id,
                    ) != (task.instance_id, config.policy_version, episode_id, group_id):
                        raise ValueError("Episode identity does not match its rollout request")

                assert record is not None and runner is not None
                scored = reward_episode(record, task.difficulty, self._grade)
                if scored.reward is None:
                    attempts.append(RolloutAttempt(scored))
                    continue

                try:
                    trace = runner.trajectory(episode_id, for_grpo=True)
                except ValueError:
                    attempts.append(RolloutAttempt(scored, "training trace unavailable"))
                    break
                if (
                    trace.episode != record
                    or trace.base_commit != record.base_commit
                    or trace.env_seed != config.seed
                ):
                    raise ValueError("Harness trajectory does not match the recorded episode")
                attempts.append(RolloutAttempt(scored))
                trajectories.append(trace.model_copy(update={"episode": scored}))
                break
        return RolloutGroup(group_id, group_size, tuple(attempts), tuple(trajectories))
