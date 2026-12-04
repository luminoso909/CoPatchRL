import math

import pytest

from copatch_rl.contracts import ExperimentGroup, Role, TopologyErrorType
from copatch_rl.dag import (
    compute_s_complex,
    fixed_dag_for_group,
    format_dag_output,
    parse_and_validate_dag,
)


def test_valid_parallel_cross_turn_dag_parses_and_counts_edges() -> None:
    raw = """diagnosis: Regression failed; run searcher and reviewer in parallel before coder.
```yaml
steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
      - agent: reviewer
        ref: [prev.coder]
  - step: 2
    agents:
      - agent: coder
        ref: [searcher, reviewer, prev.planner]
  - step: 3
    agents:
      - agent: tester
        ref: [coder]
```"""
    result = parse_and_validate_dag(
        raw, turn=2, prior_roles=(Role.SEARCHER, Role.PLANNER, Role.CODER, Role.TESTER)
    )
    assert result.yaml_parsed and result.dag_valid
    assert result.error_type == TopologyErrorType.NONE
    assert result.dag is not None
    assert result.dag.num_nodes == 4
    assert result.dag.num_steps == 3
    # Explicit refs: reviewer(prev.coder)=1 + coder(S,R,prev.P)=3 + tester(C)=1 => 5
    assert result.dag.num_edges == 5
    assert "Regression failed" in result.diagnosis


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "diagnosis: forgot yaml",
        "```yaml\nsteps: [unclosed\n```",
        "```yaml\n- not_a_mapping\n```",
        "```yaml\nsteps: []\n```\n```yaml\nsteps: []\n```",
    ],
    ids=["empty", "no-fence", "bad-yaml", "non-dict", "two-fences"],
)
def test_yaml_parse_errors_return_minus_060_category(raw: str) -> None:
    result = parse_and_validate_dag(raw, turn=1)
    assert not result.yaml_parsed and not result.dag_valid
    assert result.error_type == TopologyErrorType.YAML_PARSE_ERROR


@pytest.mark.parametrize(
    "yaml_body",
    [
        "wrong_key: []",
        "steps: []",
        "steps:\n  - step: 1\n    agents:\n      - agent: debugger\n        ref: []",
        "steps:\n  - step: 1\n    agents:\n      - agent: searcher",
        "steps:\n  - step: 1\n    agents:\n      - agent: searcher\n        ref: [prev.debugger]",
        "steps:\n  - step: true\n    agents:\n      - agent: searcher\n        ref: []",
    ],
    ids=["unknown-root", "empty-steps", "unknown-role", "missing-ref", "unknown-ref", "bool-step"],
)
def test_schema_errors_return_minus_040_category(yaml_body: str) -> None:
    result = parse_and_validate_dag(f"diagnosis: x\n```yaml\n{yaml_body}\n```", turn=2)
    assert result.yaml_parsed and not result.dag_valid
    assert result.error_type == TopologyErrorType.SCHEMA_ERROR


@pytest.mark.parametrize(
    ("turn", "prior", "yaml_body", "rule_hint"),
    [
        # Rule 1: step 1 intra-turn ref
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: searcher
        ref: [coder]
  - step: 2
    agents:
      - agent: coder
        ref: [searcher]
  - step: 3
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 1",
        ),
        # Rule 1: Turn 1 forbids prev.*
        (
            1,
            (Role.CODER,),
            """steps:
  - step: 1
    agents:
      - agent: reviewer
        ref: [prev.coder]
  - step: 2
    agents:
      - agent: coder
        ref: [reviewer]
  - step: 3
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 1",
        ),
        # Rule 2: non-consecutive step numbers
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: coder
        ref: []
  - step: 3
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 2",
        ),
        # Rule 2: prev.planner when planner did not run earlier
        (
            2,
            (Role.SEARCHER, Role.CODER, Role.TESTER),
            """steps:
  - step: 1
    agents:
      - agent: coder
        ref: [prev.planner]
  - step: 2
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 2",
        ),
        # Rule 3: coder cannot share a step with reviewer
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: coder
        ref: []
      - agent: reviewer
        ref: []
  - step: 2
    agents:
      - agent: tester
        ref: [coder, reviewer]""",
            "Rule 3",
        ),
        # Rule 4: duplicate role in same turn
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
  - step: 2
    agents:
      - agent: searcher
        ref: [searcher]
  - step: 3
    agents:
      - agent: coder
        ref: [searcher]
  - step: 4
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 4",
        ),
        # Rule 4: unused intermediate node (planner not referenced)
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
      - agent: planner
        ref: []
  - step: 2
    agents:
      - agent: coder
        ref: [searcher]
  - step: 3
    agents:
      - agent: tester
        ref: [coder]""",
            "Rule 4",
        ),
        # Rule 5: final step is not solo tester
        (
            1,
            (),
            """steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
  - step: 2
    agents:
      - agent: coder
        ref: [searcher]""",
            "Rule 5",
        ),
        # Rule 5: tester must reference current-turn coder (not only prev.coder)
        (
            2,
            (Role.CODER,),
            """steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
  - step: 2
    agents:
      - agent: tester
        ref: [searcher, prev.coder]""",
            "Rule 5",
        ),
    ],
)
def test_five_dag_hard_rules_are_strictly_enforced(
    turn: int, prior: tuple[Role, ...], yaml_body: str, rule_hint: str
) -> None:
    result = parse_and_validate_dag(
        f"diagnosis: test\n```yaml\n{yaml_body}\n```", turn=turn, prior_roles=prior
    )
    assert result.yaml_parsed and not result.dag_valid
    assert result.error_type == TopologyErrorType.DAG_RULE_ERROR
    assert result.error_detail is not None and rule_hint in result.error_detail


def test_fixed_b0_and_b1_blueprints_pass_validation_every_turn() -> None:
    for group in (ExperimentGroup.B0, ExperimentGroup.B1):
        prior: set[Role] = set()
        for turn in (1, 2, 3):
            dag = fixed_dag_for_group(group, turn, prior)
            rendered = format_dag_output(dag)
            checked = parse_and_validate_dag(rendered, turn=turn, prior_roles=prior)
            assert checked.dag_valid, checked.error_detail
            prior.update(dag.roles)
            if group == ExperimentGroup.B0 and turn == 1:
                assert dag.roles == (Role.SEARCHER, Role.CODER, Role.TESTER)
            if group == ExperimentGroup.B0 and turn >= 2:
                assert dag.num_steps == 3 and dag.num_nodes == 4
            if group == ExperimentGroup.B1:
                assert dag.num_steps == 5 and dag.num_nodes == 5


def test_s_complex_matches_v3_reference_values() -> None:
    # S -> C -> T (V=3, E=2, s=3, N_max=4) => 7.4203
    assert compute_s_complex(3, 2, 3, 4) == pytest.approx(7.4203, abs=1e-3)
    # [S, R] -> C -> T (V=4, E=3, s=3, N_max=4) => 9.32...
    assert compute_s_complex(4, 3, 3, 4) == pytest.approx(9.320, abs=5e-3)
    assert math.isfinite(compute_s_complex(2, 1, 2, 3))
    with pytest.raises(ValueError):
        compute_s_complex(1, 0, 1, 3)
