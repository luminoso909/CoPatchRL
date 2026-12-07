"""Training-only projection for Dell → GPU. No task, patch body or grader log travels."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import FiniteFloat, NonNegativeInt

from copatch_rl.contracts import ContractModel, EpisodeRecord, ExperimentGroup, NonEmpty, Trajectory
from copatch_rl.training.rollout import GroupVarianceKind, RolloutAttempt, RolloutGroup


class GRPOStepResult(ContractModel):
    """One committed group, including both policy identities and the update diagnostics."""

    group_index: NonNegativeInt
    group_id: NonEmpty
    group_sha256: NonEmpty
    instance_id: NonEmpty
    cursor: NonNegativeInt
    updates_completed: NonNegativeInt
    updated: bool
    variance_kind: GroupVarianceKind
    loss: FiniteFloat | None
    mean_kl: FiniteFloat | None
    grad_norm: FiniteFloat | None
    active_tokens: NonNegativeInt
    per_episode_active_tokens: list[NonNegativeInt]
    reference_digest: NonEmpty
    policy_version: NonEmpty
    weights_digest: NonEmpty
    policy_version_before: NonEmpty
    weights_digest_before: NonEmpty
    step_elapsed_s: FiniteFloat
    memory: dict[str, int | str]


class _PatchReceipt(ContractModel):
    instance_id: NonEmpty
    base_commit: NonEmpty
    patch_sha256: NonEmpty
    is_empty: bool
    apply_verified: bool


class _TrainingEpisode(EpisodeRecord):
    # The inherited grade validator still binds the receipt to the task, base and patch digest.
    patch: _PatchReceipt | None = None


class _TrainingTrace(Trajectory):
    episode: _TrainingEpisode


class _Attempt(ContractModel):
    episode: _TrainingEpisode
    trace_unavailable: bool


class _WireGroup(ContractModel):
    group_id: NonEmpty
    group_size: Literal[4]
    attempts: tuple[_Attempt, ...]
    trajectories: tuple[_TrainingTrace, ...]


# Positive field lists keep future harness/grader extensions on Dell until explicitly reviewed.
_EPISODE = {
    key: True
    for key in (
        "schema_version",
        "instance_id",
        "run_id",
        "episode_id",
        "root_session_id",
        "group_id",
        "experiment_group",
        "policy_version",
        "base_commit",
        "model_revisions",
        "ended_by",
        "reward",
        "prompt_tokens",
        "completion_tokens",
        "elapsed_s",
        "public_pass_official_fail",
    )
}
_EPISODE.update(
    patch=set(_PatchReceipt.model_fields),
    grade={
        "instance_id",
        "base_commit",
        "patch_sha256",
        "status",
        "f2p_passed",
        "f2p_total",
        "p2p_passed",
        "p2p_total",
        "no_regression_tests",
        "resolved",
    },
    turns={
        "__all__": {
            "turn",
            "diagnosis",
            "raw_output",
            "yaml_parsed",
            "dag_valid",
            "error_type",
            "num_nodes",
            "num_edges",
            "num_steps",
            "roles",
            "completed_roles",
            "tester_status",
            "early_stopped",
        }
    },
    reward_breakdown={
        "r_code",
        "r_turn",
        "r_topo",
        "total",
        "resolved",
        "r_f2p",
        "r_p2p",
        "no_regression_tests",
        "per_turn_topo",
        "per_turn_s_complex",
        "difficulty",
    },
)
_TRACE = {
    "episode": _EPISODE,
    "base_commit": True,
    "env_seed": True,
    "main_generations": {
        "__all__": {
            "turn": True,
            "input_ids": True,
            "generated_ids": True,
            "old_logprobs": True,
            "loss_mask": True,
            "generation_params": {
                "temperature",
                "top_k",
                "top_p",
                "do_sample",
                "enable_thinking",
                "grpo_eligible",
                "logprob_convention",
                "old_logprob_source",
                "sampling_horizon",
                "seed",
                "policy_version",
                "weights_digest",
            },
        }
    },
}


def pack_group(group: RolloutGroup) -> dict:
    """Keep all attempts and training tokens, but only public outcomes and grade counts."""
    return {
        "group_id": group.group_id,
        "group_size": group.group_size,
        "attempts": [
            {
                "episode": a.episode.model_dump(mode="json", include=_EPISODE),
                "trace_unavailable": a.trace_error is not None,
            }
            for a in group.attempts
        ],
        "trajectories": [t.model_dump(mode="json", include=_TRACE) for t in group.trajectories],
    }


def unpack_group(data: dict) -> RolloutGroup:
    msg = _WireGroup.model_validate(data)
    return RolloutGroup(
        msg.group_id,
        msg.group_size,
        tuple(
            RolloutAttempt(a.episode, "trace unavailable" if a.trace_unavailable else None)
            for a in msg.attempts
        ),
        msg.trajectories,
    )


def validate_group_policy(group: RolloutGroup, policy_version: str, weights_digest: str) -> None:
    """Both endpoints check the version stamped at sampling, before any optimizer update."""
    if group.group_size != 4 or not group.complete:
        raise ValueError("Remote GRPO requires four complete trajectories")
    if len({t.episode.episode_id for t in group.trajectories}) != 4:
        raise ValueError("Repeated episode in GRPO group")
    for ep in [*(a.episode for a in group.attempts), *(t.episode for t in group.trajectories)]:
        if (ep.group_id, ep.policy_version, ep.experiment_group) != (
            group.group_id,
            policy_version,
            ExperimentGroup.B4,
        ):
            raise ValueError("Group mixes policy versions, group IDs or experiment groups")
    for trace in group.trajectories:
        ep = trace.episode
        if not (ep.grade and ep.grade.scored and ep.patch and ep.patch.apply_verified):
            raise ValueError("Unverified patch or missing official grade in GRPO group")
        if not trace.main_generations or any(
            g.generation_params.get("policy_version") != policy_version
            or g.generation_params.get("weights_digest") != weights_digest
            or g.generation_params.get("temperature") != 1.0
            or g.generation_params.get("old_logprob_source") != "sampling_step"
            for g in trace.main_generations
        ):
            raise ValueError(
                "Sampled generation has a stale policy version, digest or distribution"
            )


def wire_digest(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()
