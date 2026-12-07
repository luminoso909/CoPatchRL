import itertools

import pytest

from copatch_rl.contracts import (
    DIFFICULTY_NODE_CAP,
    Difficulty,
    GraderResult,
    Role,
    TesterStatus,
    TopologyErrorType,
    TurnOutcome,
)
from copatch_rl.training.reward import compute_episode_reward


def _valid_turn(turn: int, v: int, e: int, s: int) -> TurnOutcome:
    roles = (Role.SEARCHER, Role.PLANNER, Role.REVIEWER, Role.CODER, Role.TESTER)[-v:]
    return TurnOutcome(
        turn=turn,  # type: ignore[arg-type]
        yaml_parsed=True,
        dag_valid=True,
        num_nodes=v,
        num_edges=e,
        num_steps=s,
        roles=roles,
        tester_status=TesterStatus.REPRO_FAILED_ON_CANDIDATE,
    )


def _invalid_turn(turn: int, err: TopologyErrorType) -> TurnOutcome:
    return TurnOutcome(
        turn=turn,  # type: ignore[arg-type]
        yaml_parsed=(err != TopologyErrorType.YAML_PARSE_ERROR),
        dag_valid=False,
        error_type=err,
        error_detail="fixture error",
    )


def _grade(
    f2p_passed: int, f2p_total: int, p2p_passed: int = 5, p2p_total: int = 5
) -> GraderResult:
    no_reg = p2p_total == 0
    resolved = f2p_passed == f2p_total and (no_reg or p2p_passed == p2p_total)
    return GraderResult(
        instance_id="repo__1",
        base_commit="abc",
        patch_sha256="sha1",
        status="GRADED",
        f2p_passed=f2p_passed,
        f2p_total=f2p_total,
        p2p_passed=p2p_passed,
        p2p_total=p2p_total,
        no_regression_tests=no_reg,
        resolved=resolved,
    )


def test_partial_execution_retains_round_without_topology_credit() -> None:
    turn = _valid_turn(1, 3, 2, 3)
    full = turn.model_copy(update={"completed_roles": turn.roles})
    partial = full.model_copy(update={"turn": 2, "completed_roles": turn.roles[:-1]})
    grade = compute_episode_reward([full, partial], _grade(0, 5), Difficulty.MEDIUM)
    assert grade is not None
    assert grade.per_turn_topo[0] > 0 and grade.per_turn_topo[1] == 0
    assert grade.per_turn_s_complex[1] is None
    assert grade.r_topo == grade.per_turn_topo[0] / 2


def test_v3_section_6_2_reference_table_scenarios() -> None:
    """Verify all 7 scenarios in docs/项目总体方案_v3.md Section 6.2 (Medium, N_max=4, 5 F2P)."""
    diff = Difficulty.MEDIUM

    # Row 1: 3 turns YAML parse failure -> -0.600
    r1 = compute_episode_reward(
        [_invalid_turn(k, TopologyErrorType.YAML_PARSE_ERROR) for k in (1, 2, 3)],
        _grade(0, 5),
        diff,
    )
    assert r1 is not None and r1.total == pytest.approx(-0.600, abs=1e-3)

    # Row 2: 3-person serial S->C->T, 0/5 fixed -> +0.037
    r2 = compute_episode_reward([_valid_turn(1, 3, 2, 3)], _grade(0, 5), diff)
    assert r2 is not None and r2.total == pytest.approx(0.037, abs=1e-3)

    # Row 3 (Counterexample A): 4-person parallel [S,R]->C->T, 4/5 fixed -> +1.355
    r3 = compute_episode_reward([_valid_turn(1, 4, 3, 3)], _grade(4, 5), diff)
    assert r3 is not None and r3.total == pytest.approx(1.355, abs=1e-3)

    # Row 4 (Extreme boundary): 2 YAML fails + Turn 3 overcap 5-person 5/5 resolved -> +2.080
    r4 = compute_episode_reward(
        [
            _invalid_turn(1, TopologyErrorType.YAML_PARSE_ERROR),
            _invalid_turn(2, TopologyErrorType.YAML_PARSE_ERROR),
            _valid_turn(3, 5, 4, 3),
        ],
        _grade(5, 5),
        diff,
    )
    assert r4 is not None and r4.total == pytest.approx(2.080, abs=1e-3)

    # Row 5 (Counterexample B): 5-person overcap, Turn 1 5/5 resolved -> +2.739 >> +1.355
    r5 = compute_episode_reward([_valid_turn(1, 5, 4, 3)], _grade(5, 5), diff)
    assert r5 is not None and r5.total == pytest.approx(2.739, abs=1e-3)
    assert r5.total > r3.total + 1.0

    # Row 6: Compliant 4-person parallel, Turn 2 5/5 resolved -> +2.805
    r6 = compute_episode_reward(
        [_valid_turn(1, 4, 3, 3), _valid_turn(2, 4, 3, 3)], _grade(5, 5), diff
    )
    assert r6 is not None and r6.total == pytest.approx(2.805, abs=1e-3)

    # Row 7: Compliant 4-person parallel, Turn 1 5/5 resolved -> +2.955 (highest)
    r7 = compute_episode_reward([_valid_turn(1, 4, 3, 3)], _grade(5, 5), diff)
    assert r7 is not None and r7.total == pytest.approx(2.955, abs=1e-3)
    assert r1.total < r2.total < r3.total < r4.total < r5.total < r6.total < r7.total


def test_exhaustive_monotonicity_every_resolved_beats_every_unresolved() -> None:
    """Exhaustively verify min(all resolved) >= 2.05 > 1.70 >= max(all unresolved)."""
    # Cover valid sparse/dense graphs, overcap graphs, and all 3 format-error tiers.
    per_turn_templates: list[tuple[str, tuple[int, int, int] | TopologyErrorType]] = [
        ("yaml_err", TopologyErrorType.YAML_PARSE_ERROR),
        ("schema_err", TopologyErrorType.SCHEMA_ERROR),
        ("dag_err", TopologyErrorType.DAG_RULE_ERROR),
    ]
    for v in range(2, 6):
        for s in range(2, v + 1):
            for e in (v - 1, v * (v - 1) // 2 + 5):
                per_turn_templates.append((f"v{v}_s{s}_e{e}", (v, e, s)))

    def _make_turn(idx: int, spec: tuple[int, int, int] | TopologyErrorType) -> TurnOutcome:
        if isinstance(spec, TopologyErrorType):
            return _invalid_turn(idx, spec)
        v, e, s = spec
        return _valid_turn(idx, v, e, s)

    min_resolved = float("inf")
    max_unresolved = float("-inf")

    best_partial = _grade(999, 1000, 1000, 1000)
    full_solved = _grade(5, 5, 5, 5)

    for difficulty in Difficulty:
        for k_run in (1, 2, 3):
            # For resolved episodes, at least one turn must be valid to edit/solve.
            for combo in itertools.product(per_turn_templates, repeat=k_run):
                turns = [_make_turn(i + 1, spec) for i, (_, spec) in enumerate(combo)]
                partial_res = compute_episode_reward(turns, best_partial, difficulty)
                assert partial_res is not None
                max_unresolved = max(max_unresolved, partial_res.total)

                if any(t.dag_valid for t in turns):
                    resolved_res = compute_episode_reward(turns, full_solved, difficulty)
                    assert resolved_res is not None
                    min_resolved = min(min_resolved, resolved_res.total)

    assert min_resolved >= 2.05, f"Resolved lower bound violated: {min_resolved}"
    assert max_unresolved < 1.70, f"Unresolved upper bound violated: {max_unresolved}"
    assert min_resolved > max_unresolved + 0.35


def test_empty_pass_to_pass_and_fault_isolation() -> None:
    turn = _valid_turn(1, 3, 2, 3)

    # Empty PASS_TO_PASS (N_p2p == 0) must use r_p2p = 1.0 without ZeroDivisionError
    no_p2p_resolved = _grade(2, 2, p2p_passed=0, p2p_total=0)
    res = compute_episode_reward([turn], no_p2p_resolved, Difficulty.EASY)
    assert res is not None
    assert res.no_regression_tests is True
    assert res.r_p2p == 1.0
    assert res.resolved is True
    assert res.r_code == 2.50
    assert res.r_turn == 0.30

    # Empty patch -> model code 0.0 (not None)
    empty_patch_grade = GraderResult(
        instance_id="repo__1",
        base_commit="abc",
        patch_sha256="empty",
        status="EMPTY_PATCH",
    )
    empty_res = compute_episode_reward([turn], empty_patch_grade, Difficulty.EASY)
    assert empty_res is not None
    assert empty_res.r_code == 0.0 and empty_res.r_turn == 0.0 and empty_res.r_topo <= 0.06

    # DELIVERY_FAULT and INFRA_ERROR must return None (never mislabeled as model score 0!)
    for fault_status in ("DELIVERY_FAULT", "INFRA_ERROR"):
        fault_grade = GraderResult(
            instance_id="repo__1",
            base_commit="abc",
            patch_sha256="bad",
            status=fault_status,  # type: ignore[arg-type]
        )
        assert compute_episode_reward([turn], fault_grade, Difficulty.EASY) is None

    # Confirm Easy/Medium/Hard caps
    assert DIFFICULTY_NODE_CAP == {Difficulty.EASY: 3, Difficulty.MEDIUM: 4, Difficulty.HARD: 5}


def test_candidate_error_settles_without_inventing_test_counts():
    grade = GraderResult(
        instance_id="repo__1", base_commit="abc", patch_sha256="sha1", status="CANDIDATE_ERROR"
    )
    assert grade.scored and not grade.resolved and grade.f2p_passed is None
    with pytest.raises(ValueError, match="must not include test counts"):
        GraderResult.model_validate({**grade.model_dump(), "f2p_passed": 0})
    reward = compute_episode_reward([_valid_turn(1, 3, 2, 3)], grade, Difficulty.MEDIUM)
    assert reward is not None and reward.r_code == reward.r_turn == 0
    assert reward.total == reward.r_topo
