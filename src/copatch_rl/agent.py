"""Dual-layer Harness: 3-turn dynamic YAML-DAG orchestrator + 5-role short-step ReAct."""

from __future__ import annotations

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

from copatch_rl import tools
from copatch_rl.contracts import (
    EpisodeRecord,
    ErrorCode,
    ExperimentGroup,
    MainGeneration,
    PublicTaskSpec,
    Role,
    RunConfig,
    TaskSpec,
    TesterStatus,
    TopologyErrorType,
    TurnOutcome,
)
from copatch_rl.dag import (
    DAGNode,
    ParsedDAG,
    fixed_dag_for_group,
    format_dag_output,
    parse_and_validate_dag,
)
from copatch_rl.execution.project import (
    RepoWorkspace,
    SandboxError,
    export_and_verify_patch,
    run_tester_verification,
)
from copatch_rl.models.project import ContextLimitError, Reply, SampledReply
from copatch_rl.training.config import HarnessSettings

MAIN_PROMPT = """You are the Main Orchestrator for repository bug fixing. You have ZERO tools.
Given a compact GitHub issue card and previous turn reports, output ONLY:
1) One line starting with `diagnosis:` (concise root cause & routing decision, <= 50 words).
2) Exactly one ```yaml fenced block using ONLY these exact YAML keys (`steps`, `step`, `agents`,
   `agent`, `ref` — no `role`, `task`, or `nodes` keys, and `ref` MUST always be a YAML list):
```yaml
steps:
  - step: 1
    agents:
      - agent: searcher
        ref: []
  - step: 2
    agents:
      - agent: coder
        ref: [searcher]
  - step: 3
    agents:
      - agent: tester
        ref: [coder]
```
Hard DAG rules over the 5 roles (`searcher`, `planner`, `coder`, `reviewer`, `tester`):
- `step` numbers are consecutive integers starting from 1; each step has ONLY `step` and `agents`.
- Each agent item has ONLY `agent` and `ref` (a list, e.g. `[]` or `[searcher, prev.coder]`).
- `step: 1` has no intra-turn refs; Turn 1 forbids `prev.*`; Turn 2/3 may ref `prev.<role>`
  only if that role appears in `executed_prior_roles`.
- Only readonly roles (`searcher`, `planner`, `reviewer`) may run in parallel in the same step;
  `coder` must be alone in its step.
- Each role appears at most once per turn; every non-final node MUST be referenced by a later step.
- The final step must be a single `tester` node whose `ref` includes `coder`."""

ROLE_PROMPTS: dict[Role, str] = {
    Role.SEARCHER: (
        "You are searcher (read-only code locator). Allowed tools: Read, Glob, Grep. "
        "Locate relevant files, classes, functions, call chains, and existing tests. "
        "Return one JSON object per step: either a tool call "
        '{"tool":"Read|Glob|Grep",...} or '
        '{"tool":"finish","report":"<concise findings>"}.'
    ),
    Role.PLANNER: (
        "You are planner (read-only root-cause & blueprint architect). Allowed tools: Read, Glob. "
        "Analyze root cause and design a concrete multi-file fix plan and edge-case checklist. "
        "Do not write source code. Return one JSON object per step: either a tool call "
        '{"tool":"Read|Glob",...} or '
        '{"tool":"finish","report":"<root cause & plan>"}.'
    ),
    Role.CODER: (
        "You are coder (sole repository patch author). "
        "Allowed tools: Read, Write, Edit, Glob, Grep, Bash. "
        "Apply minimal, clean code fixes directly on disk using Write/Edit. "
        "Return one JSON object per step: either a tool call "
        '{"tool":"Read|Write|Edit|Glob|Grep|Bash",...} or '
        '{"tool":"finish","report":"<patch summary>"}.'
    ),
    Role.REVIEWER: (
        "You are reviewer (read-only code review director). Allowed tools: Read, Glob, Grep. "
        "Audit compatibility risks, regression risks, incomplete fixes, and missed call sites. "
        "Never modify source files. Return one JSON object per step: either a tool call "
        '{"tool":"Read|Glob|Grep",...} or '
        '{"tool":"finish","report":"<review findings>"}.'
    ),
    Role.TESTER: (
        "You are tester (read-only reproduction & regression verifier). "
        "Allowed tools: Read, Glob, Grep, Bash. Never edit repository files. "
        "Craft a minimal Python repro script that fails on base_commit and passes after the fix, "
        "plus the relevant pytest regression command. Return one JSON object per step: "
        "either a tool call or "
        '{"tool":"finish","repro_script":"<python code>",'
        '"regression_cmd":["python","-m","pytest","-q","..."],"report":"<summary>"}.'
    ),
}


class Model(Protocol):
    name: str

    def reply(self, system: str, user: str, max_tokens: int) -> Reply: ...

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]: ...


class GRPOMainModel(Model, Protocol):
    def sample_for_grpo(
        self,
        system: str,
        user: str,
        *,
        turn: Literal[1, 2, 3],
        max_tokens: int,
        temperature: float = 1.0,
        generator: object | None = None,
    ) -> SampledReply: ...


class BudgetExhausted(RuntimeError):
    """Unified per-task token budget or wall-clock timeout was reached."""


@dataclass(frozen=True)
class SubAgentOutput:
    role: Role
    report: str
    repro_script: str = ""
    regression_cmd: list[str] | None = None


@dataclass(frozen=True)
class EpisodeRunResult:
    episode: EpisodeRecord
    main_generations: tuple[MainGeneration, ...]
    main_contexts: tuple[str, ...] = ()
    prior_roles_by_turn: tuple[tuple[Role, ...], ...] = ()


def json_object(text: str) -> dict[str, object]:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.partition("\n")[2].removesuffix("```").strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def build_issue_card(public_task: PublicTaskSpec, *, max_chars: int = 4000) -> dict[str, str]:
    """Construct a compact issue card from PublicTaskSpec only (zero leakage of host fields)."""
    body = public_task.problem_statement.strip()
    if len(body) > max_chars:
        head = int(max_chars * 0.7)
        tail = max_chars - head
        body = f"{body[:head]}\n...[truncated]...\n{body[-tail:]}"
    return {
        "instance_id": public_task.instance_id,
        "repo": public_task.repo,
        "base_commit": public_task.base_commit[:12],
        "problem_statement": body,
    }


class Journal:
    """Append-only JSONL event log with disposable SQLite lookup index and unified task budget."""

    def __init__(
        self,
        root: Path,
        *,
        task_token_budget: int = 32768,
        task_timeout_s: int = 600,
    ) -> None:
        if task_token_budget <= 0 or task_timeout_s <= 0:
            raise ValueError("task_token_budget and task_timeout_s must be positive")
        self.path = root / "events.jsonl"
        self.index = root / "index.sqlite3"
        self.task_token_budget = task_token_budget
        self.task_timeout_s = task_timeout_s
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._started_monotonic = time.monotonic()
        self._lock = Lock()

    @property
    def total_tokens_used(self) -> int:
        with self._lock:
            return self.prompt_tokens + self.completion_tokens

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_monotonic)

    def add(self, kind: str, **fields: object) -> None:
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            print(json.dumps({"kind": kind, **fields}, ensure_ascii=False), file=stream)
            if kind == "model":
                self.prompt_tokens += int(fields["input_tokens"])  # type: ignore[arg-type]
                self.completion_tokens += int(fields["output_tokens"])  # type: ignore[arg-type]

    def rebuild_index(self) -> None:
        if not self.path.exists():
            return
        with sqlite3.connect(self.index) as db, self.path.open(encoding="utf-8") as stream:
            db.execute("CREATE TABLE IF NOT EXISTS events (line INTEGER PRIMARY KEY, kind TEXT)")
            db.execute("DELETE FROM events")
            for line, raw in enumerate(stream, 1):
                db.execute("INSERT INTO events VALUES (?, ?)", (line, json.loads(raw)["kind"]))

    def allowance(self, per_call: int, calls: int = 1) -> int:
        if self.elapsed_s >= self.task_timeout_s:
            raise BudgetExhausted("per-task wall-clock timeout reached")
        with self._lock:
            remaining = self.task_token_budget - (self.prompt_tokens + self.completion_tokens)
        cap = min(per_call, remaining // calls)
        if cap < 1:
            raise BudgetExhausted("unified per-task token budget exhausted")
        return cap

    def generate(
        self, model: Model, requests: list[tuple[str, str, str]], limit: int
    ) -> list[Reply]:
        started_at, start = time.time(), time.monotonic()
        prompts = [(system, prompt) for _, system, prompt in requests]
        try:
            if len(prompts) == 1:
                replies = [model.reply(*prompts[0], limit)]
            else:
                replies = model.reply_many(prompts, limit)
            if len(replies) != len(prompts):
                raise RuntimeError("Model returned an incomplete batch")
        except (RuntimeError, ValueError, OSError) as exc:
            elapsed = time.monotonic() - start
            for role, system, prompt in requests:
                self.add(
                    "model_error",
                    role=role,
                    model=model.name,
                    system=system,
                    prompt=prompt,
                    started_at=started_at,
                    elapsed_s=elapsed,
                    max_tokens=limit,
                    error=str(exc),
                    usage_known=False,
                )
            if isinstance(exc, ValueError):
                raise RuntimeError(f"Model inference failed: {exc}") from exc
            raise
        elapsed = time.monotonic() - start
        for (role, system, prompt), reply in zip(requests, replies, strict=True):
            self.add(
                "model",
                role=role,
                system=system,
                prompt=prompt,
                started_at=started_at,
                elapsed_s=elapsed,
                max_tokens=limit,
                **asdict(reply),
            )
        if any(reply.output_tokens > limit for reply in replies):
            raise RuntimeError("Model returned more output tokens than its assigned limit")
        return replies

    def sample_main(
        self,
        model: GRPOMainModel,
        system: str,
        prompt: str,
        *,
        turn: Literal[1, 2, 3],
        limit: int,
        temperature: float,
        generator: object | None = None,
    ) -> SampledReply:
        started_at, start = time.time(), time.monotonic()
        try:
            sampled = model.sample_for_grpo(
                system,
                prompt,
                turn=turn,
                max_tokens=limit,
                temperature=temperature,
                generator=generator,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            elapsed = time.monotonic() - start
            self.add(
                "model_error",
                role=Role.MAIN.value,
                model=model.name,
                system=system,
                prompt=prompt,
                started_at=started_at,
                elapsed_s=elapsed,
                max_tokens=limit,
                error=str(exc),
                usage_known=False,
            )
            if isinstance(exc, ValueError):
                raise RuntimeError(f"Main GRPO sampling failed: {exc}") from exc
            raise
        elapsed = time.monotonic() - start
        self.add(
            "model",
            role=Role.MAIN.value,
            system=system,
            prompt=prompt,
            started_at=started_at,
            elapsed_s=elapsed,
            max_tokens=limit,
            **asdict(sampled.reply),
            sampling_params=sampled.generation.generation_params,
        )
        return sampled


class EpisodeMemory:
    """Three-tier memory (Layer 2: View & Main history H_k; Layer 3: per-role Mem_i)."""

    def __init__(self) -> None:
        self.executed_roles: set[Role] = set()
        self.latest_reports: dict[Role, str] = {}
        self.role_memory: dict[Role, list[str]] = {}
        self.views: list[dict[str, object]] = []
        self._lock = Lock()

    def prior_roles(self) -> frozenset[Role]:
        with self._lock:
            return frozenset(self.executed_roles)

    def resolve_prev_ref(self, role: Role) -> dict[str, str]:
        """Distinguish 'not_invoked' from 'empty_report' for cross-turn prev.<role> references."""
        with self._lock:
            if role not in self.executed_roles:
                return {"status": "not_invoked", "report": ""}
            report = self.latest_reports.get(role, "")
            if not report.strip():
                return {"status": "empty_report", "report": ""}
            return {"status": "ok", "report": report}

    def self_memory(self, role: Role) -> list[str]:
        with self._lock:
            return list(self.role_memory.get(role, ()))

    def latest_view(self) -> dict[str, object] | None:
        with self._lock:
            return dict(self.views[-1]) if self.views else None

    def record_turn(
        self,
        *,
        turn: int,
        diagnosis: str,
        dag_valid: bool,
        error_type: TopologyErrorType,
        error_detail: str | None,
        node_reports: dict[Role, str],
        tester_status: TesterStatus,
        tester_summary: str,
        diff_stat: str,
    ) -> None:
        with self._lock:
            if dag_valid:
                for role, report in node_reports.items():
                    self.executed_roles.add(role)
                    self.latest_reports[role] = report
                    summary = report.strip()[:600]
                    if summary:
                        self.role_memory.setdefault(role, []).append(f"Turn {turn}: {summary}")
            self.views.append(
                {
                    "turn": turn,
                    "diagnosis": diagnosis,
                    "dag_valid": dag_valid,
                    "error_type": error_type.value,
                    "error_detail": error_detail,
                    "roles_run": [role.value for role in node_reports],
                    "node_reports": {role.value: text[:600] for role, text in node_reports.items()},
                    "tester_status": tester_status.value,
                    "tester_summary": tester_summary[:1500],
                    "diff_stat": diff_stat,
                }
            )


def _step_limit_for_role(role: Role, settings: HarnessSettings) -> int:
    limits = settings.inner_step_limits
    return int(getattr(limits, role.value))


def _run_sub_agent(
    *,
    node: DAGNode,
    turn: int,
    issue_card: dict[str, str],
    workspace: RepoWorkspace,
    sub_model: Model,
    journal: Journal,
    memory: EpisodeMemory,
    turn_reports: dict[Role, str],
    settings: HarnessSettings,
    concurrent_siblings: int = 1,
) -> SubAgentOutput:
    """Execute one sub-agent node inside a bounded short-step ReAct loop."""
    role = node.agent
    intra_refs = {
        ref.role.value: turn_reports.get(ref.role, "") for ref in node.refs if not ref.is_prev
    }
    cross_refs = {
        ref.format(): memory.resolve_prev_ref(ref.role) for ref in node.refs if ref.is_prev
    }
    state: dict[str, object] = {
        "turn": turn,
        "role": role.value,
        "issue": issue_card,
        "allowed_tools": sorted(tools.allowed_tools(role)),
        "intra_turn_refs": intra_refs,
        "cross_turn_refs": cross_refs,
        "self_memory": memory.self_memory(role),
        "previous_view": memory.latest_view(),
        "diff_stat": workspace.diff_stat(),
        "history": [],
    }

    system = ROLE_PROMPTS[role]
    max_steps = _step_limit_for_role(role, settings)
    history: list[dict[str, str]] = []
    last_text = ""

    for inner_step in range(1, max_steps + 1):
        state["inner_step"] = inner_step
        state["inner_steps_left"] = max_steps - inner_step + 1
        state["history"] = history[-6:]
        prompt = json.dumps(state, ensure_ascii=False)
        limit = journal.allowance(settings.sub_max_tokens, calls=concurrent_siblings)
        (reply,) = journal.generate(sub_model, [(role.value, system, prompt)], limit)
        last_text = reply.text.strip()
        try:
            action = json_object(reply.text)
        except ValueError as exc:
            observation = f"Invalid JSON response: {exc}. Return a single valid JSON object."
            history.append({"step": str(inner_step), "error": observation})
            journal.add(
                "sub_error", turn=turn, role=role.value, inner_step=inner_step, error=str(exc)
            )
            continue

        tool_name = action.get("tool")
        if isinstance(tool_name, str) and tool_name.strip().lower() == "finish":
            raw_report = action.get("report")
            report = raw_report.strip() if isinstance(raw_report, str) else ""
            raw_repro = action.get("repro_script") if role == Role.TESTER else ""
            repro_script = raw_repro if isinstance(raw_repro, str) else ""
            raw_reg = action.get("regression_cmd") if role == Role.TESTER else None
            regression_cmd = (
                [str(item) for item in raw_reg]
                if isinstance(raw_reg, list) and all(isinstance(item, str) for item in raw_reg)
                else None
            )
            journal.add(
                "sub_finish",
                turn=turn,
                role=role.value,
                inner_step=inner_step,
                report=report[:1000],
            )
            return SubAgentOutput(
                role=role,
                report=report,
                repro_script=repro_script,
                regression_cmd=regression_cmd,
            )

        try:
            output = tools.execute_tool(role, workspace, action)
            journal.add(
                "tool_call",
                turn=turn,
                role=role.value,
                inner_step=inner_step,
                tool=str(tool_name),
                ok=True,
                output_preview=output[:500],
            )
            history.append(
                {"step": str(inner_step), "tool": str(tool_name), "output": output[:3000]}
            )
        except (PermissionError, ValueError) as exc:
            journal.add(
                "tool_call",
                turn=turn,
                role=role.value,
                inner_step=inner_step,
                tool=str(tool_name),
                ok=False,
                error=str(exc),
            )
            history.append({"step": str(inner_step), "tool": str(tool_name), "error": str(exc)})

    fallback_report = last_text[:1000]
    journal.add(
        "sub_step_cap",
        turn=turn,
        role=role.value,
        max_steps=max_steps,
        fallback_report=fallback_report,
    )
    return SubAgentOutput(role=role, report=fallback_report)


def _execute_dag_turn(
    *,
    dag: ParsedDAG,
    turn: int,
    issue_card: dict[str, str],
    workspace: RepoWorkspace,
    sub_model: Model,
    journal: Journal,
    memory: EpisodeMemory,
    settings: HarnessSettings,
    default_regression_cmd: list[str] | None,
) -> tuple[dict[Role, str], TesterStatus, str]:
    """Run all layers of a validated DAG sequentially; run readonly siblings concurrently."""
    turn_reports: dict[Role, str] = {}
    tester_output: SubAgentOutput | None = None

    for layer in dag.steps:
        if len(layer.agents) == 1:
            node = layer.agents[0]
            result = _run_sub_agent(
                node=node,
                turn=turn,
                issue_card=issue_card,
                workspace=workspace,
                sub_model=sub_model,
                journal=journal,
                memory=memory,
                turn_reports=turn_reports,
                settings=settings,
            )
            turn_reports[node.agent] = result.report
            if node.agent == Role.TESTER:
                tester_output = result
        else:
            # Rule 3 guarantees multi-agent layers contain only readonly roles on the same tree.
            with ThreadPoolExecutor(max_workers=len(layer.agents)) as pool:
                futures = [
                    (
                        node,
                        pool.submit(
                            _run_sub_agent,
                            node=node,
                            turn=turn,
                            issue_card=issue_card,
                            workspace=workspace,
                            sub_model=sub_model,
                            journal=journal,
                            memory=memory,
                            turn_reports=dict(turn_reports),
                            settings=settings,
                            concurrent_siblings=len(layer.agents),
                        ),
                    )
                    for node in layer.agents
                ]
                for node, future in futures:
                    result = future.result()
                    turn_reports[node.agent] = result.report

    assert tester_output is not None, "Rule 5 guarantees a terminal tester node"
    verification = run_tester_verification(
        workspace,
        repro_script=tester_output.repro_script,
        regression_cmd=(
            tester_output.regression_cmd
            if tester_output.regression_cmd is not None
            else default_regression_cmd
        ),
    )
    journal.add(
        "tester_verify",
        turn=turn,
        status=verification.status.value,
        summary=verification.summary[:1500],
    )
    tester_combined = (
        f"{tester_output.report}\n[{verification.status.value}] {verification.summary}".strip()
    )
    turn_reports[Role.TESTER] = tester_combined
    return turn_reports, verification.status, verification.summary


def run_episode(
    task: TaskSpec,
    config: RunConfig,
    workspace: RepoWorkspace,
    *,
    sub_model: Model,
    main_model: Model | None = None,
    episode_id: str,
    run_id: str,
    group_id: str | None = None,
    harness: HarnessSettings | None = None,
    sample_for_grpo: bool = False,
    grpo_temperature: float = 1.0,
    grpo_generator: object | None = None,
    default_regression_cmd: list[str] | None = None,
    catch_infra: bool = False,
) -> EpisodeRunResult:
    """Execute one full episode (up to 3 turns) and auto-seal its verified patch artifact."""
    settings = harness or HarnessSettings()
    public_task = task.public_view()
    issue_card = build_issue_card(public_task)

    uses_main = config.experiment_group not in (ExperimentGroup.B0, ExperimentGroup.B1)
    if uses_main and main_model is None:
        raise ValueError(f"Experiment group {config.experiment_group.value!r} requires main_model")

    journal = Journal(
        workspace.root,
        task_token_budget=settings.task_token_budget,
        task_timeout_s=settings.task_timeout_s,
    )
    journal.add(
        "start",
        instance_id=public_task.instance_id,
        repo=public_task.repo,
        base_commit=workspace.base_commit,
        experiment_group=config.experiment_group.value,
        policy_version=config.policy_version,
        episode_id=episode_id,
        group_id=group_id,
        max_turns=settings.max_turns,
        task_token_budget=settings.task_token_budget,
        task_timeout_s=settings.task_timeout_s,
    )

    memory = EpisodeMemory()
    turn_outcomes: list[TurnOutcome] = []
    main_generations: list[MainGeneration] = []
    main_contexts: list[str] = []
    prior_roles_by_turn: list[tuple[Role, ...]] = []
    ended_by = ErrorCode.MAX_TURNS_REACHED

    model_revisions: dict[Role, str] = {
        Role.SEARCHER: sub_model.name,
        Role.PLANNER: sub_model.name,
        Role.CODER: sub_model.name,
        Role.REVIEWER: sub_model.name,
        Role.TESTER: sub_model.name,
    }
    if main_model is not None:
        model_revisions[Role.MAIN] = main_model.name

    try:
        for turn in range(1, settings.max_turns + 1):
            turn_lit: Literal[1, 2, 3] = turn  # type: ignore[assignment]
            prior_roles = memory.prior_roles()

            if not uses_main:
                main_context = ""
                dag = fixed_dag_for_group(config.experiment_group, turn, prior_roles)
                raw_output = format_dag_output(dag)
                validation = parse_and_validate_dag(raw_output, turn=turn, prior_roles=prior_roles)
            else:
                assert main_model is not None
                main_context = json.dumps(
                    {
                        "turn": turn,
                        "max_turns": settings.max_turns,
                        "issue": issue_card,
                        "executed_prior_roles": sorted(role.value for role in prior_roles),
                        "history_views": memory.views,
                        "diff_stat": workspace.diff_stat(),
                        "tokens_remaining": max(
                            0, settings.task_token_budget - journal.total_tokens_used
                        ),
                    },
                    ensure_ascii=False,
                )
                limit = journal.allowance(settings.main_max_tokens)
                if sample_for_grpo:
                    sampled = journal.sample_main(
                        main_model,  # type: ignore[arg-type]
                        MAIN_PROMPT,
                        main_context,
                        turn=turn_lit,
                        limit=limit,
                        temperature=grpo_temperature,
                        generator=grpo_generator,
                    )
                    raw_output = sampled.reply.text
                    main_generations.append(sampled.generation)
                else:
                    (reply,) = journal.generate(
                        main_model, [(Role.MAIN.value, MAIN_PROMPT, main_context)], limit
                    )
                    raw_output = reply.text
                validation = parse_and_validate_dag(raw_output, turn=turn, prior_roles=prior_roles)
            main_contexts.append(main_context)
            prior_roles_by_turn.append(tuple(sorted(prior_roles, key=lambda r: r.value)))

            journal.add(
                "dag_validation",
                turn=turn,
                yaml_parsed=validation.yaml_parsed,
                dag_valid=validation.dag_valid,
                error_type=validation.error_type.value,
                error_detail=validation.error_detail,
                diagnosis=validation.diagnosis,
            )

            if not validation.dag_valid or validation.dag is None:
                # Invalid YAML consumes the turn, skips 8B workers, and preserves prior code edits.
                memory.record_turn(
                    turn=turn,
                    diagnosis=validation.diagnosis,
                    dag_valid=False,
                    error_type=validation.error_type,
                    error_detail=validation.error_detail,
                    node_reports={},
                    tester_status=TesterStatus.NOT_RUN,
                    tester_summary="",
                    diff_stat=workspace.diff_stat(),
                )
                turn_outcomes.append(
                    TurnOutcome(
                        turn=turn_lit,
                        diagnosis=validation.diagnosis,
                        raw_output=raw_output,
                        yaml_parsed=validation.yaml_parsed,
                        dag_valid=False,
                        error_type=validation.error_type,
                        error_detail=validation.error_detail,
                        tester_status=TesterStatus.NOT_RUN,
                        early_stopped=False,
                    )
                )
                continue

            parsed_dag = validation.dag
            try:
                turn_reports, tester_status, tester_summary = _execute_dag_turn(
                    dag=parsed_dag,
                    turn=turn,
                    issue_card=issue_card,
                    workspace=workspace,
                    sub_model=sub_model,
                    journal=journal,
                    memory=memory,
                    settings=settings,
                    default_regression_cmd=default_regression_cmd,
                )
            except BudgetExhausted:
                turn_outcomes.append(
                    TurnOutcome(
                        turn=turn_lit,
                        diagnosis=parsed_dag.diagnosis,
                        raw_output=raw_output,
                        yaml_parsed=True,
                        dag_valid=True,
                        error_type=TopologyErrorType.NONE,
                        error_detail=None,
                        num_nodes=parsed_dag.num_nodes,
                        num_edges=parsed_dag.num_edges,
                        num_steps=parsed_dag.num_steps,
                        roles=parsed_dag.roles,
                        tester_status=TesterStatus.TIMEOUT,
                        early_stopped=False,
                    )
                )
                raise
            early_stopped = tester_status == TesterStatus.REPRO_VERIFIED_PASS
            memory.record_turn(
                turn=turn,
                diagnosis=parsed_dag.diagnosis,
                dag_valid=True,
                error_type=TopologyErrorType.NONE,
                error_detail=None,
                node_reports=turn_reports,
                tester_status=tester_status,
                tester_summary=tester_summary,
                diff_stat=workspace.diff_stat(),
            )
            turn_outcomes.append(
                TurnOutcome(
                    turn=turn_lit,
                    diagnosis=parsed_dag.diagnosis,
                    raw_output=raw_output,
                    yaml_parsed=True,
                    dag_valid=True,
                    error_type=TopologyErrorType.NONE,
                    error_detail=None,
                    num_nodes=parsed_dag.num_nodes,
                    num_edges=parsed_dag.num_edges,
                    num_steps=parsed_dag.num_steps,
                    roles=parsed_dag.roles,
                    tester_status=tester_status,
                    early_stopped=early_stopped,
                )
            )
            if early_stopped:
                ended_by = ErrorCode.EARLY_STOPPED
                break

        patch = export_and_verify_patch(workspace, public_task.instance_id)
        if not patch.apply_verified:
            ended_by = ErrorCode.DELIVERY_FAULT
        journal.add(
            "patch_export",
            ended_by=ended_by.value,
            is_empty=patch.is_empty,
            apply_verified=patch.apply_verified,
            patch_sha256=patch.patch_sha256,
            added=list(patch.added_files),
            changed=list(patch.changed_files),
            deleted=list(patch.deleted_files),
            verification_error=patch.verification_error,
        )
    except BudgetExhausted as exc:
        ended_by = ErrorCode.BUDGET_EXHAUSTED
        journal.add("budget_stop", reason=str(exc))
        patch = export_and_verify_patch(workspace, public_task.instance_id)
        if not patch.apply_verified:
            ended_by = ErrorCode.DELIVERY_FAULT
        journal.add(
            "patch_export",
            ended_by=ended_by.value,
            is_empty=patch.is_empty,
            apply_verified=patch.apply_verified,
            patch_sha256=patch.patch_sha256,
            verification_error=patch.verification_error,
        )
    except (ContextLimitError, SandboxError, RuntimeError, OSError) as exc:
        journal.add(
            "error",
            reason="context_limit" if isinstance(exc, ContextLimitError) else "infra_error",
            error=str(exc),
            prompt_tokens=journal.prompt_tokens,
            completion_tokens=journal.completion_tokens,
        )
        if not catch_infra:
            raise
        ended_by = ErrorCode.INFRA_ERROR
        patch = None
    finally:
        journal.rebuild_index()

    episode = EpisodeRecord(
        instance_id=public_task.instance_id,
        run_id=run_id,
        episode_id=episode_id,
        root_session_id=f"{episode_id}-main",
        group_id=group_id,
        experiment_group=config.experiment_group,
        policy_version=config.policy_version,
        base_commit=workspace.base_commit,
        model_revisions=model_revisions,
        ended_by=ended_by,
        turns=tuple(turn_outcomes),
        patch=patch,
        prompt_tokens=journal.prompt_tokens,
        completion_tokens=journal.completion_tokens,
        elapsed_s=journal.elapsed_s,
    )
    return EpisodeRunResult(
        episode=episode,
        main_generations=tuple(main_generations),
        main_contexts=tuple(main_contexts),
        prior_roles_by_turn=tuple(prior_roles_by_turn),
    )
