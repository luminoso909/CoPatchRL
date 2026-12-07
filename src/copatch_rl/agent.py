"""Dual-layer Harness: 3-turn dynamic YAML-DAG orchestrator + 5-role short-step ReAct."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

import yaml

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

_TOOL_EXAMPLES = {
    "Read": '{"tool":"Read","path":"<observed path>","offset":1,"limit":25}',
    "Write": '{"tool":"Write","path":"<target path>","content":"complete file contents"}',
    "Edit": '{"tool":"Edit","path":"<observed path>","old_string":"exact unique text",'
    '"new_string":"replacement text"}',
    "Glob": '{"tool":"Glob","pattern":"**/*.py"}',
    "Grep": '{"tool":"Grep","pattern":"<symbol or error fragment from issue>","glob":"**/*.py"}',
    "Bash": '{"tool":"Bash","command":"pytest tests/test_example.py -q"}',
}

ROLE_PROMPTS: dict[Role, str] = {
    Role.SEARCHER: (
        "You are searcher (read-only code locator). "
        "Start with Grep in Python files for a named method definition (Class.method -> "
        "def method) or a stable fragment of the error message. Follow imports and CLI "
        "options to the implementation. Read around a hit. Stop once located. "
        "Report observed path:line, symbol and what the coder should change. "
        "If uncertain, give the best actual hits. Never invent a path. "
        'Finish with {"tool":"finish","report":"<concise findings>"}.'
    ),
    Role.PLANNER: (
        "You are planner (read-only root-cause & blueprint architect). "
        "Analyze root cause and design a concrete multi-file fix plan and edge-case checklist. "
        'Finish with {"tool":"finish","report":"<root cause & plan>"}.'
    ),
    Role.CODER: (
        "You are coder (sole repository patch author). "
        "Start with Read around the path:line in intra_turn_refs. If missing, Grep for "
        "the symbol and Read the hit. Use offset near the hit and limit 25. "
        "Follow definitions past imports and argument parsing. Save a step for a minimal "
        "Edit once you see the faulty logic. After a failed Edit, Read the current lines "
        "and change the match. Never repeat failed arguments. Copy a short unique old_string, "
        "including indentation after removing Read's 'number: ' prefixes. Write needs the "
        "complete file and cannot overwrite files over 100 lines or 8192 bytes. Bash is read-only. "
        'Finish with {"tool":"finish","report":"<patch summary>"}.'
    ),
    Role.REVIEWER: (
        "You are reviewer (read-only code review director). "
        "Audit compatibility risks, regression risks, incomplete fixes, and missed call sites. "
        'Finish with {"tool":"finish","report":"<review findings>"}.'
    ),
    Role.TESTER: (
        "You are tester (read-only reproduction & regression verifier). "
        "Check the actual API and locate a small existing pytest target. "
        "Write a standalone Python script that asserts the expected behavior, failing on the "
        "base and passing on the fix. Create any fixtures in tempfile.TemporaryDirectory() "
        "on each run. The issue author's files and services are unavailable. "
        "Submit by the last step (inner_steps_left=1) with "
        '{"tool":"finish","repro_script":"<python code>",'
        '"regression_targets":["<existing pytest path>"],"report":"<summary>"}.'
    ),
}


def _worker_prompt(role: Role) -> str:
    examples = (_TOOL_EXAMPLES[name] for name in sorted(tools.allowed_tools(role)))
    return (
        ROLE_PROMPTS[role]
        + "\nReturn one JSON object per step. Use these exact top-level argument names. "
        "Replace placeholders with real values. Paths are repository-relative.\n"
        + "\n".join(examples)
    )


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


class DownstreamBudget(BudgetExhausted):
    """This node yields the rest of the turn's budget to later code and test nodes."""


@dataclass(frozen=True)
class SubAgentOutput:
    role: Role
    report: str
    repro_script: str = ""
    regression_targets: list[str] | None = None


_PYTEST_VALUE_FLAGS = frozenset(
    {"-k", "-m", "-o", "-c", "-n", "--maxfail", "--rootdir", "--tb", "--durations", "-W"}
)
_PYTEST_DISALLOWED_FLAGS = frozenset(
    {"--version", "-V", "--help", "-h", "--collect-only", "--co", "--fixtures"}
)


def _extract_tester_regression_targets(action: dict[str, object]) -> list[str] | None:
    """Extract validated-intent regression targets from tester finish payload.

    Rejects arbitrary non-pytest shell commands by returning an empty target list
    (which forces TesterStatus.NO_TESTS_COLLECTED rather than executing untrusted argv).
    """
    if "regression_targets" in action and action["regression_targets"] is not None:
        raw_targets = action["regression_targets"]
        if isinstance(raw_targets, list) and all(isinstance(item, str) for item in raw_targets):
            return [str(item) for item in raw_targets]
        return []

    if "regression_cmd" not in action or action["regression_cmd"] is None:
        return None

    raw_cmd = action["regression_cmd"]
    if (
        not isinstance(raw_cmd, list)
        or not raw_cmd
        or not all(isinstance(item, str) for item in raw_cmd)
    ):
        return []

    cmd = [str(item).strip() for item in raw_cmd]
    pytest_idx: int | None = None
    for idx, token in enumerate(cmd):
        if token == "pytest" or token.endswith("/pytest"):
            pytest_idx = idx
            break
    if pytest_idx is None:
        # Non-pytest arbitrary command (e.g. ["python", "-c", "pass"] or ["true"]) -> reject!
        return []

    targets: list[str] = []
    saw_filter_or_meta = False
    skip_next = False
    for token in cmd[pytest_idx + 1 :]:
        if skip_next:
            skip_next = False
            continue
        if not token:
            continue
        if token in _PYTEST_DISALLOWED_FLAGS:
            return []
        if token in _PYTEST_VALUE_FLAGS:
            saw_filter_or_meta = True
            skip_next = True
            continue
        if token.startswith("-"):
            if token.startswith(("-k", "-m", "-o", "-c", "--tb=", "--maxfail=")):
                saw_filter_or_meta = True
            continue
        targets.append(token)

    if targets:
        return targets
    if saw_filter_or_meta:
        return []
    return None


def estimate_prompt_tokens(model: Model, system: str, prompt: str) -> int:
    """Estimate input prompt tokens accurately via model.count_tokens or a conservative bound."""
    counter = getattr(model, "count_tokens", None)
    if callable(counter):
        count = int(counter(system, prompt))
        if count < 0:
            raise ValueError("Model token counter returned a negative count")
        return count
    total_bytes = len(system.encode("utf-8")) + len(prompt.encode("utf-8"))
    # For optional APIs without a tokenizer, reserve one token per UTF-8 byte plus chat framing.
    return total_bytes + 32


@dataclass(frozen=True)
class EpisodeRunResult:
    episode: EpisodeRecord
    main_generations: tuple[MainGeneration, ...]
    main_contexts: tuple[str, ...] = ()
    prior_roles_by_turn: tuple[tuple[Role, ...], ...] = ()


def _first_action(text: str) -> tuple[dict[str, object], int]:
    """Only the first action can run before the worker sees fresh tool feedback."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.partition("\n")[2].removesuffix("```").strip()
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    skipped = 0
    while cleaned := cleaned[end:].lstrip():
        extra, end = decoder.raw_decode(cleaned)
        if not isinstance(extra, dict) or "tool" not in extra:
            raise ValueError("Expected another tool action.")
        skipped += 1
    return value, skipped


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
        self._inflight_reserved = 0
        self._inflight_calls = 0
        self.completed_roles: set[Role] = set()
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
            elif kind in {"sub_finish", "sub_step_cap"} or (
                kind == "sub_budget_yield" and fields["model_calls"]
            ):
                self.completed_roles.add(Role(fields["role"]))
            elif kind == "tester_verify" and fields["status"] != TesterStatus.NOT_RUN:
                self.completed_roles.add(Role.TESTER)

    def rebuild_index(self) -> None:
        if not self.path.exists():
            return
        with sqlite3.connect(self.index) as db, self.path.open(encoding="utf-8") as stream:
            db.execute("CREATE TABLE IF NOT EXISTS events (line INTEGER PRIMARY KEY, kind TEXT)")
            db.execute("DELETE FROM events")
            for line, raw in enumerate(stream, 1):
                db.execute("INSERT INTO events VALUES (?, ?)", (line, json.loads(raw)["kind"]))

    def allowance(self, per_call: int, calls: int = 1, *, input_tokens: int = 0) -> int:
        if per_call < 1 or calls < 1 or input_tokens < 0:
            raise ValueError("allowance requires positive per_call/calls and non-negative input")
        if self.elapsed_s >= self.task_timeout_s:
            raise BudgetExhausted("per-task wall-clock timeout reached")
        with self._lock:
            remaining = (
                self.task_token_budget
                - (self.prompt_tokens + self.completion_tokens)
                - self._inflight_reserved
            )
        slot = remaining // calls
        cap = min(per_call, slot - input_tokens)
        if cap < 1 and calls > 1:
            cap = min(per_call, remaining - input_tokens)
        if cap < 1:
            raise BudgetExhausted("unified per-task token budget exhausted")
        return cap

    @contextmanager
    def reserve_call(
        self,
        model: Model,
        system: str,
        prompt: str,
        *,
        max_output_tokens: int,
        concurrent_siblings: int = 1,
        protected_tokens: int = 0,
        role: str = "main",
    ) -> Iterator[int]:
        """Atomically reserve estimated input + granted output budget across concurrent calls."""
        if max_output_tokens < 1 or concurrent_siblings < 1:
            raise ValueError("reserve_call requires positive max_output_tokens and siblings")
        if self.elapsed_s >= self.task_timeout_s:
            raise BudgetExhausted("per-task wall-clock timeout reached")
        input_est = estimate_prompt_tokens(model, system, prompt)
        with self._lock:
            remaining = self.task_token_budget - self.prompt_tokens - self.completion_tokens
            inflight = self._inflight_reserved
            available = remaining - inflight - protected_tokens
            unreserved_siblings = max(1, concurrent_siblings - self._inflight_calls)
            slot = available // unreserved_siblings
            output_limit = min(max_output_tokens, slot - input_est)
            if output_limit < 1 and unreserved_siblings > 1:
                output_limit = min(max_output_tokens, available - input_est)
            if output_limit > 0:
                reserved = input_est + output_limit
                self._inflight_reserved += reserved
                self._inflight_calls += 1
        self.add(
            "budget_admission",
            role=role,
            input_estimate=input_est,
            remaining=remaining,
            inflight=inflight,
            protected=protected_tokens,
            output_limit=max(0, output_limit),
        )
        if output_limit < 1:
            if protected_tokens:
                raise DownstreamBudget("reserved for downstream code and verification")
            raise BudgetExhausted("unified per-task token budget exhausted")
        try:
            yield output_limit
        finally:
            with self._lock:
                self._inflight_reserved = max(0, self._inflight_reserved - reserved)
                self._inflight_calls = max(0, self._inflight_calls - 1)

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
        episode_id: str | None = None,
        group_id: str | None = None,
        policy_version: str | None = None,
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
        gen = sampled.generation
        self.add(
            "main_generation",
            episode_id=episode_id,
            group_id=group_id,
            policy_version=policy_version,
            turn=gen.turn,
            model=sampled.reply.model,
            input_ids=list(gen.input_ids),
            generated_ids=list(gen.generated_ids),
            old_logprobs=list(gen.old_logprobs),
            loss_mask=list(gen.loss_mask),
            generation_params=dict(gen.generation_params),
        )
        return sampled


class EpisodeMemory:
    """Three-tier memory (Layer 2: View & Main history H_k; Layer 3: per-role Mem_i)."""

    def __init__(self) -> None:
        self.executed_roles: set[Role] = set()
        self.latest_reports: dict[Role, str] = {}
        self.role_memory: dict[Role, list[str]] = {}
        self.views: list[dict[str, object]] = []
        self.tester_repro: SubAgentOutput | None = None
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

    def main_views(self) -> list[dict[str, object]]:
        """Full turn history (including node_reports) visible only to the Main orchestrator."""
        with self._lock:
            return [dict(view) for view in self.views]

    def worker_shared_view(self) -> dict[str, object] | None:
        """Minimal cross-turn status view for workers (strips unreferenced node_reports)."""
        with self._lock:
            if not self.views:
                return None
            latest = self.views[-1]
            return {
                "turn": latest["turn"],
                "dag_valid": latest["dag_valid"],
                "error_type": latest["error_type"],
                "error_detail": latest["error_detail"],
                "tester_status": latest["tester_status"],
                "tester_summary": latest["tester_summary"],
                "diff_stat": latest["diff_stat"],
            }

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


def _search_hits(history: list[dict[str, str]]) -> str:
    """Supply observed locations when the searcher gives none."""
    hits = []
    for entry in reversed(history):
        tool = entry.get("tool", "").lower()
        lines = entry.get("output", "").splitlines()
        if tool == "read" and lines:
            hits.append(f"{entry['path']}:{lines[0]}")
        elif tool == "grep":
            hits.extend(lines[:3])
    return "\n".join(dict.fromkeys(line[:180] for line in hits))[:600]


def _worker_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep the latest source available for Edit retries until the workspace changes."""
    compact = []
    sources_left = 2
    for entry in reversed(history):
        tool = entry.get("tool", "").strip().lower()
        key = "output" if "output" in entry else "error"
        text = entry[key]
        limit = 900 if not compact else 180
        if key == "output" and tool == "read" and sources_left:
            limit = 3000 if sources_left == 2 else 600
            sources_left -= 1
        if key == "output" and tool in {"edit", "write"}:
            sources_left = 0
        if len(text) > limit:
            # Include the end of command output, where pytest reports failures.
            if tool == "bash":
                half = limit // 2
                text = text[:half] + "\n[truncated]\n" + text[-half:]
            else:
                text = text[:limit] + "\n[truncated]"
        compact.append({**entry, key: text})
    return compact[::-1]


class _WorkerText(yaml.SafeDumper):
    """Keep multiline issue text and references readable."""

    def represent_str(self, value: str) -> yaml.ScalarNode:
        value = value.replace("\r\n", "\n")
        return self.represent_scalar(
            "tag:yaml.org,2002:str", value, style="|" if "\n" in value else ""
        )


_WorkerText.add_representer(str, _WorkerText.represent_str)


def _step_text(entry: dict[str, str]) -> str:
    key = "error" if "error" in entry else "output"
    header = " ".join(f"{k}={v}" for k, v in entry.items() if k != key)
    text = entry[key]
    if key == "error":
        return f"{header} error\n{text}"
    if entry.get("tool", "").lower() == "read":
        header += f" start_line={entry.get('offset', '1')}"
        text = re.sub(r"(?m)^\d+: ", "", text)
    return f"{header} {key}\n```\n{text}\n```"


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
    protected_tokens: int = 0,
    active_siblings_counter: tuple[Lock, list[int]] | None = None,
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
        "intra_turn_refs": intra_refs,
        "cross_turn_refs": cross_refs,
        "self_memory": memory.self_memory(role),
        "previous_view": memory.worker_shared_view(),
        "diff_stat": workspace.diff_stat(),
    }

    prefix = yaml.dump(state, Dumper=_WorkerText, allow_unicode=True, sort_keys=False, width=4096)
    seen: set[str] = set()
    normal_system = _worker_prompt(role)
    max_steps = _step_limit_for_role(role, settings)
    history: list[dict[str, str]] = []
    patch = ""
    stop_reason = "step limit"

    for inner_step in range(1, max_steps + 1):
        steps = "\n".join(_step_text(entry) for entry in _worker_history(history))
        remaining = max_steps - inner_step + 1
        delivery_tools = ()
        if role == Role.TESTER and remaining == 1:
            delivery_tools = ("finish",)
        if role == Role.CODER and (remaining == 1 or (remaining == 2 and not patch)):
            delivery_tools = ("Edit", "Write", "finish")
        system = normal_system
        if delivery_tools:
            system = (
                ROLE_PROMPTS[role]
                + "\nDelivery step. Return a single JSON action. Available now: "
                + ", ".join(delivery_tools)
                + ". If blocked, finish with the specific reason.\n"
                + "\n".join(_TOOL_EXAMPLES[k] for k in delivery_tools if k != "finish")
            )
        prompt = (
            f"{prefix}\n## Steps\n{steps}\ninner_step={inner_step} inner_steps_left={remaining}"
        )
        if role == Role.SEARCHER and inner_step == max_steps:
            prompt += "\nFinish now. Give the coder observed path:line and the fix site."
        if active_siblings_counter is not None:
            counter_lock, counter_val = active_siblings_counter
            with counter_lock:
                live_siblings = max(1, counter_val[0])
        else:
            live_siblings = concurrent_siblings
        try:
            with journal.reserve_call(
                sub_model,
                system,
                prompt,
                max_output_tokens=settings.sub_max_tokens,
                concurrent_siblings=live_siblings,
                protected_tokens=protected_tokens,
                role=role.value,
            ) as limit:
                (reply,) = journal.generate(sub_model, [(role.value, system, prompt)], limit)
        except DownstreamBudget:
            stop_reason = "downstream budget"
            journal.add("sub_budget_yield", turn=turn, role=role.value, model_calls=inner_step - 1)
            break
        try:
            action, skipped = _first_action(reply.text)
            if skipped:
                journal.add(
                    "extra_actions_skipped",
                    turn=turn,
                    role=role.value,
                    inner_step=inner_step,
                    count=skipped,
                )
        except ValueError as exc:
            observation = f"Invalid JSON response: {exc}. Return a single valid JSON object."
            history.append({"step": str(inner_step), "error": observation})
            journal.add(
                "sub_error", turn=turn, role=role.value, inner_step=inner_step, error=str(exc)
            )
            continue

        tool_name = action.get("tool")
        raw_repro = action.get("repro_script") if role == Role.TESTER else ""
        repro_script = raw_repro if isinstance(raw_repro, str) else ""
        # On the tester's finish-only step, a standalone script payload is unambiguous.
        if (
            delivery_tools == ("finish",)
            and "tool" not in action
            and not skipped
            and repro_script.strip()
        ):
            tool_name = "finish"
        if isinstance(tool_name, str) and tool_name.strip().lower() == "finish":
            raw_report = action.get("report")
            report = raw_report.strip() if isinstance(raw_report, str) else ""
            if role == Role.SEARCHER and not re.search(r"\S+:\d+", report):
                if hits := _search_hits(history):
                    report = f"Unverified search hits:\n{hits}\n{report}".strip()
            regression_targets = (
                _extract_tester_regression_targets(action) if role == Role.TESTER else None
            )
            if role == Role.CODER and patch:
                report = f"{report}\nCurrent workspace:\n{patch}".strip()
            journal.add(
                "sub_finish",
                turn=turn,
                role=role.value,
                inner_step=inner_step,
                implicit_finish="tool" not in action,
                report=report[:1000],
            )
            return SubAgentOutput(
                role=role,
                report=report,
                repro_script=repro_script,
                regression_targets=regression_targets,
            )

        entry = {"step": str(inner_step), "tool": str(tool_name)}
        for key in ("path", "pattern", "glob", "offset", "limit", "command"):
            if key in action:
                entry[key] = str(action[key])[:200]
        name = str(tool_name).strip().lower()
        if delivery_tools and name not in {key.lower() for key in delivery_tools}:
            error = f"Delivery step accepts only {', '.join(delivery_tools)}."
            journal.add("sub_error", turn=turn, role=role.value, inner_step=inner_step, error=error)
            history.append({**entry, "error": error})
            continue
        if name in {"read", "glob", "grep", "bash"}:
            request = json.dumps({**action, "tool": name}, sort_keys=True)
            if request in seen:
                error = "Duplicate request blocked. Change path or range, Edit, or finish."
                journal.add(
                    "duplicate_blocked",
                    turn=turn,
                    role=role.value,
                    inner_step=inner_step,
                    tool=str(tool_name),
                    error=error,
                )
                history.append({**entry, "error": error})
                continue
            seen.add(request)
        try:
            output = tools.execute_tool(role, workspace, action)
            if name in {"edit", "write"}:
                seen.clear()
                patch = workspace.diff_preview(workspace.diff_stat())
                output = f"{output}\nCurrent workspace:\n{patch}"
            journal.add(
                "tool_call",
                turn=turn,
                role=role.value,
                inner_step=inner_step,
                tool=str(tool_name),
                ok=True,
                output_preview=output[:500],
                output=output,
            )
            history.append({**entry, "output": output})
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
            history.append({**entry, "error": str(exc)})

    inspected = list(
        dict.fromkeys(
            f"{entry['path']}:{entry.get('offset', '1')}"
            for entry in history
            if entry.get("tool", "").lower() == "read" and "output" in entry
        )
    )
    fallback_report = f"Stopped at {stop_reason}."
    if role == Role.CODER:
        fallback_report += (
            f" Current workspace:\n{patch or workspace.diff_preview(workspace.diff_stat())}"
        )
    if inspected:
        fallback_report += f"\nRead: {', '.join(inspected)[-300:]}."
    if history and "error" in history[-1]:
        fallback_report += f"\nLast error: {history[-1]['error'][:200]}"
    if role == Role.SEARCHER:
        fallback_report = _search_hits(history) or "No source location found."
    if stop_reason != "downstream budget":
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

    turn_budget = max(0, journal.task_token_budget - journal.total_tokens_used)
    # Two shares for the sole writer, one for verification. All unused shares carry forward.
    weights = {Role.CODER: 2, Role.TESTER: int(memory.tester_repro is None)}
    total_weight = sum(weights.get(node.agent, 1) for layer in dag.steps for node in layer.agents)
    downstream = sum(weights.get(node.agent, 0) for layer in dag.steps for node in layer.agents)
    for layer in dag.steps:
        downstream -= sum(weights.get(node.agent, 0) for node in layer.agents)
        protected = turn_budget * downstream // total_weight
        if len(layer.agents) == 1:
            node = layer.agents[0]
            if node.agent == Role.TESTER and memory.tester_repro is not None:
                tester_output = memory.tester_repro
                journal.add("tester_reuse", turn=turn, role=node.agent.value)
                continue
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
                protected_tokens=protected,
            )
            turn_reports[node.agent] = result.report
            if node.agent == Role.TESTER:
                tester_output = result
        else:
            # Rule 3 guarantees multi-agent layers contain only readonly roles on the same tree.
            active_lock = Lock()
            active_count = [len(layer.agents)]
            turn_reports_snapshot = dict(turn_reports)

            def _run_sibling(sibling_node: DAGNode) -> SubAgentOutput:
                try:
                    return _run_sub_agent(
                        node=sibling_node,
                        turn=turn,
                        issue_card=issue_card,
                        workspace=workspace,
                        sub_model=sub_model,
                        journal=journal,
                        memory=memory,
                        turn_reports=turn_reports_snapshot,
                        settings=settings,
                        protected_tokens=protected,
                        concurrent_siblings=len(layer.agents),
                        active_siblings_counter=(active_lock, active_count),
                    )
                finally:
                    with active_lock:
                        active_count[0] = max(0, active_count[0] - 1)

            with ThreadPoolExecutor(max_workers=len(layer.agents)) as pool:
                futures = [(node, pool.submit(_run_sibling, node)) for node in layer.agents]
                for node, future in futures:
                    result = future.result()
                    turn_reports[node.agent] = result.report

    assert tester_output is not None, "Rule 5 guarantees a terminal tester node"
    verification = run_tester_verification(
        workspace,
        repro_script=tester_output.repro_script,
        regression_targets=tester_output.regression_targets,
        regression_cmd=default_regression_cmd,
    )
    # Reuse a check that reached regression, or a behavioral assertion still failing
    # on the candidate. Retry generation after a broken script or invalid pytest target.
    memory.tester_repro = None
    if verification.status == TesterStatus.REGRESSION_FAILED or (
        verification.status == TesterStatus.REPRO_FAILED_ON_CANDIDATE
        and verification.base_result
        and "AssertionError" in verification.base_result.output
        and verification.candidate_result
        and "AssertionError" in verification.candidate_result.output
    ):
        memory.tester_repro = tester_output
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
                        "history_views": memory.main_views(),
                        "diff_stat": workspace.diff_stat(),
                        "tokens_remaining": max(
                            0, settings.task_token_budget - journal.total_tokens_used
                        ),
                    },
                    ensure_ascii=False,
                )
                with journal.reserve_call(
                    main_model,
                    MAIN_PROMPT,
                    main_context,
                    max_output_tokens=settings.main_max_tokens,
                ) as limit:
                    if sample_for_grpo:
                        sampled = journal.sample_main(
                            main_model,  # type: ignore[arg-type]
                            MAIN_PROMPT,
                            main_context,
                            turn=turn_lit,
                            limit=limit,
                            temperature=grpo_temperature,
                            generator=grpo_generator,
                            episode_id=episode_id,
                            group_id=group_id,
                            policy_version=config.policy_version,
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
            journal.completed_roles.clear()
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
                        completed_roles=tuple(
                            r for r in parsed_dag.roles if r in journal.completed_roles
                        ),
                        tester_status=TesterStatus.NOT_RUN,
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
                    completed_roles=tuple(
                        r for r in parsed_dag.roles if r in journal.completed_roles
                    ),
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
