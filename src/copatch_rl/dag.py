"""YAML layered-DAG parsing, 5-rule validation, S_complex density, and fixed B0/B1 plans."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from dataclasses import dataclass

import yaml

from copatch_rl.contracts import (
    READONLY_ROLES,
    SUB_ROLES,
    ExperimentGroup,
    Role,
    TopologyErrorType,
)

_SUB_ROLE_NAMES: dict[str, Role] = {role.value: role for role in SUB_ROLES}
_YAML_FENCE_RE = re.compile(r"```[yY][aA][mM][lL][ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL)
_DIAGNOSIS_RE = re.compile(r"^[ \t]*diagnosis[ \t]*:[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class RefSpec:
    role: Role
    is_prev: bool = False

    def format(self) -> str:
        return f"prev.{self.role.value}" if self.is_prev else self.role.value


@dataclass(frozen=True)
class DAGNode:
    agent: Role
    refs: tuple[RefSpec, ...] = ()


@dataclass(frozen=True)
class DAGStep:
    step: int
    agents: tuple[DAGNode, ...]


@dataclass(frozen=True)
class ParsedDAG:
    diagnosis: str
    steps: tuple[DAGStep, ...]

    @property
    def num_nodes(self) -> int:
        return sum(len(layer.agents) for layer in self.steps)

    @property
    def num_edges(self) -> int:
        return sum(len(node.refs) for layer in self.steps for node in layer.agents)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def roles(self) -> tuple[Role, ...]:
        return tuple(node.agent for layer in self.steps for node in layer.agents)

    def canonical_signature(self) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], ...]:
        """Order-invariant structural key for SFT deduplication."""
        return tuple(
            tuple(
                sorted(
                    (node.agent.value, tuple(sorted(ref.format() for ref in node.refs)))
                    for node in layer.agents
                )
            )
            for layer in self.steps
        )


@dataclass(frozen=True)
class DAGValidationResult:
    yaml_parsed: bool
    dag_valid: bool
    error_type: TopologyErrorType
    error_detail: str | None
    diagnosis: str
    dag: ParsedDAG | None


def _extract_diagnosis(raw_output: str, yaml_start: int) -> str:
    prefix = raw_output[:yaml_start]
    match = _DIAGNOSIS_RE.search(prefix)
    return match.group(1).strip() if match else ""


def _parse_ref_string(value: object) -> RefSpec | None:
    if not isinstance(value, str):
        return None
    token = value.strip()
    if token.startswith("prev."):
        role_name = token.removeprefix("prev.")
        role = _SUB_ROLE_NAMES.get(role_name)
        return RefSpec(role=role, is_prev=True) if role is not None else None
    role = _SUB_ROLE_NAMES.get(token)
    return RefSpec(role=role, is_prev=False) if role is not None else None


def parse_and_validate_dag(
    raw_output: str,
    *,
    turn: int,
    prior_roles: Collection[Role] = (),
) -> DAGValidationResult:
    """Parse Main's 1-line diagnosis + YAML fence and enforce the 5 v3 DAG hard rules."""
    if turn not in (1, 2, 3):
        raise ValueError("turn must be 1, 2, or 3")
    prior_set = frozenset(prior_roles)
    if not isinstance(raw_output, str) or not raw_output.strip():
        return DAGValidationResult(
            yaml_parsed=False,
            dag_valid=False,
            error_type=TopologyErrorType.YAML_PARSE_ERROR,
            error_detail="Main output is empty",
            diagnosis="",
            dag=None,
        )

    matches = list(_YAML_FENCE_RE.finditer(raw_output))
    if len(matches) != 1:
        detail = (
            "Expected exactly one ```yaml fenced block"
            if matches
            else "Missing ```yaml fenced block"
        )
        return DAGValidationResult(
            yaml_parsed=False,
            dag_valid=False,
            error_type=TopologyErrorType.YAML_PARSE_ERROR,
            error_detail=detail,
            diagnosis="",
            dag=None,
        )

    match = matches[0]
    diagnosis = _extract_diagnosis(raw_output, match.start())
    try:
        payload = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        return DAGValidationResult(
            yaml_parsed=False,
            dag_valid=False,
            error_type=TopologyErrorType.YAML_PARSE_ERROR,
            error_detail=f"YAML parse failed: {exc}",
            diagnosis=diagnosis,
            dag=None,
        )

    if not isinstance(payload, dict):
        return DAGValidationResult(
            yaml_parsed=False,
            dag_valid=False,
            error_type=TopologyErrorType.YAML_PARSE_ERROR,
            error_detail="YAML root must be a mapping",
            diagnosis=diagnosis,
            dag=None,
        )

    # Stage 2: Schema & required fields / known sub-role names (-0.40)
    unknown_root = set(payload) - {"steps"}
    if unknown_root or "steps" not in payload:
        return DAGValidationResult(
            yaml_parsed=True,
            dag_valid=False,
            error_type=TopologyErrorType.SCHEMA_ERROR,
            error_detail="YAML root must contain only the 'steps' key",
            diagnosis=diagnosis,
            dag=None,
        )
    raw_steps = payload["steps"]
    if not isinstance(raw_steps, list) or not raw_steps:
        return DAGValidationResult(
            yaml_parsed=True,
            dag_valid=False,
            error_type=TopologyErrorType.SCHEMA_ERROR,
            error_detail="'steps' must be a nonempty list",
            diagnosis=diagnosis,
            dag=None,
        )

    parsed_steps: list[DAGStep] = []
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            return DAGValidationResult(
                yaml_parsed=True,
                dag_valid=False,
                error_type=TopologyErrorType.SCHEMA_ERROR,
                error_detail="Each step entry must be a mapping",
                diagnosis=diagnosis,
                dag=None,
            )
        if set(raw_step) != {"step", "agents"}:
            return DAGValidationResult(
                yaml_parsed=True,
                dag_valid=False,
                error_type=TopologyErrorType.SCHEMA_ERROR,
                error_detail="Each step must contain exactly 'step' and 'agents'",
                diagnosis=diagnosis,
                dag=None,
            )
        step_num = raw_step["step"]
        raw_agents = raw_step["agents"]
        if type(step_num) is not int or not isinstance(raw_agents, list) or not raw_agents:
            return DAGValidationResult(
                yaml_parsed=True,
                dag_valid=False,
                error_type=TopologyErrorType.SCHEMA_ERROR,
                error_detail="'step' must be an int and 'agents' must be a nonempty list",
                diagnosis=diagnosis,
                dag=None,
            )

        nodes: list[DAGNode] = []
        for raw_agent in raw_agents:
            if not isinstance(raw_agent, dict) or set(raw_agent) != {"agent", "ref"}:
                return DAGValidationResult(
                    yaml_parsed=True,
                    dag_valid=False,
                    error_type=TopologyErrorType.SCHEMA_ERROR,
                    error_detail="Each agent entry must contain exactly 'agent' and 'ref'",
                    diagnosis=diagnosis,
                    dag=None,
                )
            agent_name = raw_agent["agent"]
            raw_refs = raw_agent["ref"]
            if not isinstance(agent_name, str) or agent_name not in _SUB_ROLE_NAMES:
                return DAGValidationResult(
                    yaml_parsed=True,
                    dag_valid=False,
                    error_type=TopologyErrorType.SCHEMA_ERROR,
                    error_detail=f"Unknown sub-agent role: {agent_name!r}",
                    diagnosis=diagnosis,
                    dag=None,
                )
            if not isinstance(raw_refs, list):
                return DAGValidationResult(
                    yaml_parsed=True,
                    dag_valid=False,
                    error_type=TopologyErrorType.SCHEMA_ERROR,
                    error_detail="'ref' must be a list of role references",
                    diagnosis=diagnosis,
                    dag=None,
                )
            refs: list[RefSpec] = []
            for raw_ref in raw_refs:
                parsed_ref = _parse_ref_string(raw_ref)
                if parsed_ref is None:
                    return DAGValidationResult(
                        yaml_parsed=True,
                        dag_valid=False,
                        error_type=TopologyErrorType.SCHEMA_ERROR,
                        error_detail=f"Invalid role reference: {raw_ref!r}",
                        diagnosis=diagnosis,
                        dag=None,
                    )
                refs.append(parsed_ref)
            nodes.append(DAGNode(agent=_SUB_ROLE_NAMES[agent_name], refs=tuple(refs)))
        parsed_steps.append(DAGStep(step=step_num, agents=tuple(nodes)))

    # Stage 3: 5 DAG hard validation rules (-0.20)
    def _rule_fail(detail: str) -> DAGValidationResult:
        return DAGValidationResult(
            yaml_parsed=True,
            dag_valid=False,
            error_type=TopologyErrorType.DAG_RULE_ERROR,
            error_detail=detail,
            diagnosis=diagnosis,
            dag=None,
        )

    # Rule 2a: step numbers must be consecutive starting from 1.
    step_numbers = [layer.step for layer in parsed_steps]
    if step_numbers != list(range(1, len(parsed_steps) + 1)):
        return _rule_fail("Rule 2 violated: step numbers must be consecutive starting from 1")

    seen_roles: dict[Role, int] = {}
    intra_consumers: set[Role] = set()

    for layer in parsed_steps:
        # Rule 3: read-only parallelism only; coder and tester must occupy solo steps.
        if len(layer.agents) > 1:
            non_readonly = [
                node.agent.value for node in layer.agents if node.agent not in READONLY_ROLES
            ]
            if non_readonly:
                return _rule_fail(
                    f"Rule 3 violated: non-readonly roles {non_readonly} cannot run in parallel"
                )

        # Rule 4a: each role appears at most once per turn.
        layer_roles: set[Role] = set()
        for node in layer.agents:
            if node.agent in seen_roles or node.agent in layer_roles:
                return _rule_fail(
                    f"Rule 4 violated: role {node.agent.value!r} appears more than once in one turn"
                )
            layer_roles.add(node.agent)

            # Reject duplicate refs on the same node.
            if len(set(node.refs)) != len(node.refs):
                return _rule_fail(f"Rule 2 violated: duplicate ref entries on {node.agent.value!r}")

            for ref in node.refs:
                if ref.is_prev:
                    # Rule 1 & Rule 2: Turn 1 forbids prev.*; Turn 2/3 requires executed prior role.
                    if turn == 1:
                        return _rule_fail(
                            f"Rule 1 violated: Turn 1 cannot reference {ref.format()!r}"
                        )
                    if ref.role not in prior_set:
                        return _rule_fail(
                            f"Rule 2 violated: {ref.format()!r} was not executed in a prior turn"
                        )
                else:
                    # Rule 1: step 1 has no intra-turn refs.
                    if layer.step == 1:
                        return _rule_fail(
                            f"Rule 1 violated: step 1 cannot have intra-turn ref {ref.format()!r}"
                        )
                    # Rule 2: intra-turn ref must point to a strictly earlier step.
                    producer_step = seen_roles.get(ref.role)
                    if producer_step is None or producer_step >= layer.step:
                        return _rule_fail(
                            f"Rule 2 violated: {node.agent.value!r} references "
                            f"{ref.role.value!r} which did not run in an earlier step"
                        )
                    intra_consumers.add(ref.role)

        for role in layer_roles:
            seen_roles[role] = layer.step

    # Rule 5: final step must be a solo tester whose intra-turn ref includes coder.
    last_step = parsed_steps[-1]
    if len(last_step.agents) != 1 or last_step.agents[0].agent != Role.TESTER:
        return _rule_fail("Rule 5 violated: final step must be a single tester node")
    tester_node = last_step.agents[0]
    if not any((not ref.is_prev) and ref.role == Role.CODER for ref in tester_node.refs):
        return _rule_fail("Rule 5 violated: tester must reference current-turn coder")

    # Rule 4b: conciseness — every non-final node must be referenced by a later node in this turn.
    for layer in parsed_steps[:-1]:
        for node in layer.agents:
            if node.agent not in intra_consumers:
                return _rule_fail(
                    f"Rule 4 violated: unused node {node.agent.value!r} is never referenced"
                )

    return DAGValidationResult(
        yaml_parsed=True,
        dag_valid=True,
        error_type=TopologyErrorType.NONE,
        error_detail=None,
        diagnosis=diagnosis,
        dag=ParsedDAG(diagnosis=diagnosis, steps=tuple(parsed_steps)),
    )


def compute_s_complex(num_nodes: int, num_edges: int, num_steps: int, n_max: int) -> float:
    """Compute bounded-input graph efficiency score S_complex (v3 Section 6.1.3)."""
    if num_nodes < 2:
        raise ValueError("num_nodes must be >= 2 for a valid DAG")
    if num_edges < 0:
        raise ValueError("num_edges must be nonnegative")
    if not 1 <= num_steps <= num_nodes:
        raise ValueError("num_steps must satisfy 1 <= num_steps <= num_nodes")
    if n_max < 1:
        raise ValueError("n_max must be positive")
    s_node = math.exp(-num_nodes / n_max)
    s_edge = math.exp(-num_edges / (num_nodes * (num_nodes - 0.5)))
    s_depth = 1.0 - (num_steps / num_nodes)
    return math.exp(s_node + 2.0 * s_edge + s_depth)


def format_dag_output(dag: ParsedDAG) -> str:
    """Render a ParsedDAG into Main's canonical 1-line diagnosis + fenced YAML string."""
    lines = [f"diagnosis: {dag.diagnosis}", "```yaml", "steps:"]
    for layer in dag.steps:
        lines.append(f"  - step: {layer.step}")
        lines.append("    agents:")
        for node in layer.agents:
            refs_str = ", ".join(ref.format() for ref in node.refs)
            lines.append(f"      - agent: {node.agent.value}")
            lines.append(f"        ref: [{refs_str}]")
    lines.append("```")
    return "\n".join(lines)


def fixed_dag_for_group(
    group: ExperimentGroup,
    turn: int,
    prior_roles: Collection[Role] = (),
) -> ParsedDAG:
    """Return deterministic handwritten topology for B0 (strong rule) and B1 (full serial)."""
    if turn not in (1, 2, 3):
        raise ValueError("turn must be 1, 2, or 3")
    prior_set = frozenset(prior_roles)
    if group == ExperimentGroup.B0:
        if turn == 1:
            return ParsedDAG(
                diagnosis="B0 Turn 1: minimal S -> C -> T workflow.",
                steps=(
                    DAGStep(1, (DAGNode(Role.SEARCHER, ()),)),
                    DAGStep(2, (DAGNode(Role.CODER, (RefSpec(Role.SEARCHER),)),)),
                    DAGStep(3, (DAGNode(Role.TESTER, (RefSpec(Role.CODER),)),)),
                ),
            )
        reviewer_refs = (RefSpec(Role.CODER, is_prev=True),) if Role.CODER in prior_set else ()
        return ParsedDAG(
            diagnosis=f"B0 Turn {turn}: failed previous turn, parallel [S, R] -> C -> T.",
            steps=(
                DAGStep(
                    1,
                    (
                        DAGNode(Role.SEARCHER, ()),
                        DAGNode(Role.REVIEWER, reviewer_refs),
                    ),
                ),
                DAGStep(
                    2,
                    (DAGNode(Role.CODER, (RefSpec(Role.SEARCHER), RefSpec(Role.REVIEWER))),),
                ),
                DAGStep(3, (DAGNode(Role.TESTER, (RefSpec(Role.CODER),)),)),
            ),
        )
    if group == ExperimentGroup.B1:
        reviewer_refs = [RefSpec(Role.PLANNER)]
        if turn > 1 and Role.CODER in prior_set:
            reviewer_refs.append(RefSpec(Role.CODER, is_prev=True))
        return ParsedDAG(
            diagnosis=f"B1 Turn {turn}: full serial S -> P -> R -> C -> T.",
            steps=(
                DAGStep(1, (DAGNode(Role.SEARCHER, ()),)),
                DAGStep(2, (DAGNode(Role.PLANNER, (RefSpec(Role.SEARCHER),)),)),
                DAGStep(3, (DAGNode(Role.REVIEWER, tuple(reviewer_refs)),)),
                DAGStep(
                    4,
                    (DAGNode(Role.CODER, (RefSpec(Role.PLANNER), RefSpec(Role.REVIEWER))),),
                ),
                DAGStep(5, (DAGNode(Role.TESTER, (RefSpec(Role.CODER),)),)),
            ),
        )
    raise ValueError(f"Group {group.value!r} uses dynamic Main DAG generation, not a fixed DAG")
