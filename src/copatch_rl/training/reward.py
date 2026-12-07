"""Single-settlement monotonic v3 episodic reward (R_code + R_turn + R_topo)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from copatch_rl.contracts import (
    DIFFICULTY_NODE_CAP,
    Difficulty,
    EpisodeRecord,
    ErrorCode,
    GraderResult,
    PatchArtifact,
    RewardBreakdown,
    TesterStatus,
    TopologyErrorType,
    TurnOutcome,
)
from copatch_rl.dag import compute_s_complex

Grade = Callable[[PatchArtifact], GraderResult]

FORMAT_PENALTIES: dict[TopologyErrorType, float] = {
    TopologyErrorType.YAML_PARSE_ERROR: -0.60,
    TopologyErrorType.SCHEMA_ERROR: -0.40,
    TopologyErrorType.DAG_RULE_ERROR: -0.20,
}


def compute_code_reward(
    grade: GraderResult,
) -> tuple[float, float, float, bool, bool] | None:
    """Return (r_code, r_f2p, r_p2p, resolved, no_regression_tests) or None on fault."""
    if not grade.scored:
        return None
    if grade.status == "CANDIDATE_ERROR":
        return (0.0, 0.0, 0.0, False, grade.no_regression_tests)
    if grade.status == "EMPTY_PATCH":
        return (0.0, 0.0, 1.0, False, False)

    assert grade.f2p_passed is not None and grade.f2p_total is not None
    assert grade.p2p_passed is not None and grade.p2p_total is not None
    r_f2p = grade.f2p_passed / grade.f2p_total
    no_regression = grade.p2p_total == 0
    r_p2p = 1.0 if no_regression else (grade.p2p_passed / grade.p2p_total)
    resolved = grade.resolved
    if r_f2p == 0.0:
        r_code = 0.0
    else:
        r_code = 1.50 * r_f2p * r_p2p + (1.00 if resolved else 0.0)
    return (r_code, r_f2p, r_p2p, resolved, no_regression)


def compute_turn_reward(resolved: bool, turns_run: int) -> float:
    """Early-stopping efficiency bonus awarded ONLY when officially resolved."""
    if not resolved:
        return 0.0
    if turns_run == 1:
        return 0.30
    if turns_run == 2:
        return 0.15
    return 0.0


def compute_turn_topo_reward(
    turn: TurnOutcome,
    difficulty: Difficulty,
    *,
    f2p_zero: bool,
) -> tuple[float, float | None]:
    """Compute bounded per-turn topology reward in [-0.60, +0.20] and optional S_complex."""
    if not turn.dag_valid:
        if turn.error_type not in FORMAT_PENALTIES:
            raise ValueError(f"Invalid turn missing recognized error_type: {turn.error_type!r}")
        return (FORMAT_PENALTIES[turn.error_type], None)

    # Keep the attempted round in the denominator, without rewarding an unexecuted plan.
    if turn.completed_roles is not None and len(turn.completed_roles) < turn.num_nodes:
        return (0.0, None)

    n_max = DIFFICULTY_NODE_CAP[difficulty]
    s_complex = compute_s_complex(turn.num_nodes, turn.num_edges, turn.num_steps, n_max)
    if turn.num_nodes <= n_max:
        reward = 0.20 * min(s_complex / 12.0, 1.0)
        if f2p_zero:
            reward *= 0.3
        return (reward, s_complex)

    penalty = 0.25 * math.tanh((n_max - turn.num_nodes) / n_max)
    return (penalty, s_complex)


def compute_episode_reward(
    turns: Sequence[TurnOutcome],
    grade: GraderResult,
    difficulty: Difficulty,
) -> RewardBreakdown | None:
    """Settle the full episode reward once: R(tau) = R_code + R_turn + R_topo.

    Returns None when the grade reflects a DELIVERY_FAULT or INFRA_ERROR so GRPO
    retries or skips the group rather than mislabeling an engineering fault as model score 0.
    """
    code_result = compute_code_reward(grade)
    if code_result is None:
        return None
    if not turns or len(turns) > 3:
        raise ValueError(f"Episode must contain 1 to 3 turns, got {len(turns)}")

    r_code, r_f2p, r_p2p, resolved, no_regression = code_result
    turns_run = len(turns)
    r_turn = compute_turn_reward(resolved, turns_run)

    per_turn_topo: list[float] = []
    per_turn_sc: list[float | None] = []
    f2p_zero = r_f2p == 0.0
    for turn in turns:
        topo_val, sc_val = compute_turn_topo_reward(turn, difficulty, f2p_zero=f2p_zero)
        per_turn_topo.append(topo_val)
        per_turn_sc.append(sc_val)

    r_topo = math.fsum(per_turn_topo) / turns_run
    total = r_code + r_turn + r_topo
    return RewardBreakdown(
        r_code=r_code,
        r_turn=r_turn,
        r_topo=r_topo,
        total=total,
        resolved=resolved,
        r_f2p=r_f2p,
        r_p2p=r_p2p,
        no_regression_tests=no_regression,
        per_turn_topo=tuple(per_turn_topo),
        per_turn_s_complex=tuple(per_turn_sc),
        difficulty=difficulty,
    )


def reward_episode(
    record: EpisodeRecord,
    difficulty: Difficulty,
    grade: Grade,
) -> EpisodeRecord:
    """Grade a sealed episode and attach its reward breakdown; faults yield reward=None."""
    if record.ended_by == ErrorCode.INFRA_ERROR or record.patch is None:
        return EpisodeRecord.model_validate(
            {
                **record.model_dump(),
                "grade": None,
                "reward_breakdown": None,
                "reward": None,
                "public_pass_official_fail": False,
            }
        )

    if record.ended_by == ErrorCode.DELIVERY_FAULT or not record.patch.apply_verified:
        fault_receipt = GraderResult(
            instance_id=record.instance_id,
            base_commit=record.base_commit,
            patch_sha256=record.patch.patch_sha256,
            image_tag=record.patch.image_tag,
            status="DELIVERY_FAULT",
            error_detail=record.patch.verification_error or "patch verification failed",
        )
        return EpisodeRecord.model_validate(
            {
                **record.model_dump(),
                "ended_by": ErrorCode.DELIVERY_FAULT,
                "grade": fault_receipt,
                "reward_breakdown": None,
                "reward": None,
                "public_pass_official_fail": False,
            }
        )

    receipt = grade(record.patch)
    breakdown = compute_episode_reward(record.turns, receipt, difficulty)
    public_green = any(
        turn.tester_status == TesterStatus.REPRO_VERIFIED_PASS for turn in record.turns
    )
    public_pass_official_fail = bool(
        public_green and breakdown is not None and not breakdown.resolved
    )
    return EpisodeRecord.model_validate(
        {
            **record.model_dump(),
            "grade": receipt,
            "reward_breakdown": breakdown,
            "reward": breakdown.total if breakdown is not None else None,
            "public_pass_official_fail": public_pass_official_fail,
        }
    )
