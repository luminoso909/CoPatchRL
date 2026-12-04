"""Stage 4 pre-step (Step 2.5): Container-free synthetic SFT augmentation and audit export."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from copatch_rl.agent import MAIN_PROMPT, Model, build_issue_card
from copatch_rl.contracts import (
    DIFFICULTY_NODE_CAP,
    Difficulty,
    Role,
    SFTSample,
    TaskSpec,
    TesterStatus,
    TopologyErrorType,
)
from copatch_rl.dag import parse_and_validate_dag
from copatch_rl.training.config import HarnessSettings
from copatch_rl.training.sft import SFTFilterReport, filter_sft_samples

ScenarioName = Literal["turn1_initial", "turn2_regression_failed", "turn2_repro_failure"]


@dataclass(frozen=True)
class SyntheticPromptSpec:
    """One leak-free synthetic turn scenario (visible_context has zero private metadata)."""

    instance_id: str
    scenario: ScenarioName
    episode_id: str
    turn: Literal[1, 2]
    difficulty: Difficulty
    prior_roles: tuple[Role, ...]
    visible_context: str
    teacher_instruction: str


def _default_turn1_prior_roles(difficulty: Difficulty) -> tuple[Role, ...]:
    if difficulty == Difficulty.EASY:
        return (Role.SEARCHER, Role.CODER, Role.TESTER)
    if difficulty == Difficulty.MEDIUM:
        return (Role.SEARCHER, Role.PLANNER, Role.CODER, Role.TESTER)
    return (Role.SEARCHER, Role.PLANNER, Role.REVIEWER, Role.CODER, Role.TESTER)


def _synthetic_prior_reports(roles: Sequence[Role], repo: str) -> dict[str, str]:
    templates = {
        Role.SEARCHER: f"Located target module and related tests inside {repo}.",
        Role.PLANNER: "Drafted root-cause analysis and minimal cross-function fix plan.",
        Role.REVIEWER: "Flagged edge-case compatibility and potential caller regressions.",
        Role.CODER: "Applied initial candidate patch addressing the reported issue.",
        Role.TESTER: "Executed Fail-on-Base, Pass-on-Candidate, and regression checks.",
    }
    return {role.value: templates[role] for role in roles}


def _build_main_context(
    *,
    task: TaskSpec,
    turn: Literal[1, 2],
    prior_roles: Sequence[Role],
    history_views: list[dict[str, object]],
    diff_stat: str,
    tokens_remaining: int,
    max_turns: int = 3,
) -> str:
    """Build exact agent.py-compatible Main visible_context using strictly public_view()."""
    public_task = task.public_view()
    return json.dumps(
        {
            "turn": turn,
            "max_turns": max_turns,
            "issue": build_issue_card(public_task),
            "executed_prior_roles": sorted(role.value for role in prior_roles),
            "history_views": history_views,
            "diff_stat": diff_stat,
            "tokens_remaining": tokens_remaining,
        },
        ensure_ascii=False,
    )


def _teacher_guidance(
    *,
    turn: Literal[1, 2],
    difficulty: Difficulty,
    prior_roles: Sequence[Role],
    scenario: ScenarioName,
) -> str:
    n_max = DIFFICULTY_NODE_CAP[difficulty]
    prior_list = ", ".join(f"prev.{r.value}" for r in sorted(prior_roles, key=lambda r: r.value))
    if difficulty == Difficulty.EASY:
        tier_hint = (
            "Compact scope (<=3 nodes): e.g. Turn 1 `searcher -> coder -> tester`; "
            "Turn 2 `reviewer(prev.coder) -> coder -> tester` or `searcher -> coder -> tester`."
        )
    elif difficulty == Difficulty.MEDIUM:
        tier_hint = (
            "Moderate scope (<=4 nodes): leverage planner/reviewer where helpful — "
            "e.g. Turn 1 `searcher -> planner -> coder -> tester`; "
            "Turn 2 parallel `[searcher, reviewer]` -> `coder` -> `tester`."
        )
    else:
        tier_hint = (
            "Multi-file / complex scope (<=5 nodes): leverage parallel readonly collaboration — "
            "e.g. Turn 1 `searcher` -> parallel `[planner, reviewer]` -> `coder` -> `tester`; "
            "Turn 2 parallel `[searcher, reviewer]` -> `planner` -> `coder` -> `tester`."
        )
    if turn == 1:
        hint = (
            "Choose a Turn 1 layered DAG tailored to the issue complexity. "
            "Do NOT use any prev.* refs in Turn 1."
        )
    elif scenario == "turn2_regression_failed":
        hint = (
            "Turn 1's patch fixed the repro but broke an existing regression test. "
            "Route Turn 2 to review regression impact and repair the patch cleanly "
            f"(available cross-turn refs: {prior_list})."
        )
    else:
        hint = (
            "Turn 1 failed verification (candidate still failed reproduction or repro script "
            "did not fail on base_commit). Re-diagnose and adjust the Turn 2 team topology "
            f"(available cross-turn refs: {prior_list})."
        )
    return (
        f"[Teacher Offline Guidance — do NOT mention this guidance in diagnosis]\n"
        f"- Strict per-turn node cap: at most {n_max} agents in this YAML DAG "
        f"(2 <= |V| <= {n_max}).\n"
        f"- {tier_hint}\n"
        f"- {hint}\n"
        f"- Output ONLY one `diagnosis:` line (<= 50 words) followed by one ```yaml block.\n"
        f"- Every non-final node must be referenced by a later step; coder must be alone in its "
        f"step; tester must be alone in the final step and its ref must include coder."
    )


def build_synthetic_scenarios_for_task(
    task: TaskSpec,
    task_index: int,
    *,
    harness: HarnessSettings | None = None,
) -> tuple[SyntheticPromptSpec, SyntheticPromptSpec, SyntheticPromptSpec]:
    """Create 3 turn-level scenarios per task: 1 initial Turn 1 + 2 Turn 2 failure recoveries."""
    settings = harness or HarnessSettings()
    budget = settings.task_token_budget
    prior_roles = _default_turn1_prior_roles(task.difficulty)
    prior_reports = _synthetic_prior_reports(prior_roles, task.repo)
    prior_diff_stat = "M (modified target module from Turn 1)"

    # Scenario 1: Turn 1 initial routing.
    ctx_t1 = _build_main_context(
        task=task,
        turn=1,
        prior_roles=(),
        history_views=[],
        diff_stat="(no changes)",
        tokens_remaining=budget,
        max_turns=settings.max_turns,
    )
    spec_t1 = SyntheticPromptSpec(
        instance_id=task.instance_id,
        scenario="turn1_initial",
        episode_id=f"syn-{task.instance_id}-t1",
        turn=1,
        difficulty=task.difficulty,
        prior_roles=(),
        visible_context=ctx_t1,
        teacher_instruction=_teacher_guidance(
            turn=1,
            difficulty=task.difficulty,
            prior_roles=(),
            scenario="turn1_initial",
        ),
    )

    # Scenario 2: Turn 2 after regression_failed.
    view_reg = {
        "turn": 1,
        "diagnosis": "Initial localization and candidate patch attempt.",
        "dag_valid": True,
        "error_type": TopologyErrorType.NONE.value,
        "error_detail": None,
        "roles_run": [role.value for role in prior_roles],
        "node_reports": prior_reports,
        "tester_status": TesterStatus.REGRESSION_FAILED.value,
        "tester_summary": (
            "Repro passed on candidate, but existing regression test suite failed (exit 1): "
            "AssertionError in an existing caller test after Turn 1 edit."
        ),
        "diff_stat": prior_diff_stat,
    }
    ctx_t2_reg = _build_main_context(
        task=task,
        turn=2,
        prior_roles=prior_roles,
        history_views=[view_reg],
        diff_stat=prior_diff_stat,
        tokens_remaining=max(2048, budget // 2),
        max_turns=settings.max_turns,
    )
    spec_t2_reg = SyntheticPromptSpec(
        instance_id=task.instance_id,
        scenario="turn2_regression_failed",
        episode_id=f"syn-{task.instance_id}-t2-reg",
        turn=2,
        difficulty=task.difficulty,
        prior_roles=prior_roles,
        visible_context=ctx_t2_reg,
        teacher_instruction=_teacher_guidance(
            turn=2,
            difficulty=task.difficulty,
            prior_roles=prior_roles,
            scenario="turn2_regression_failed",
        ),
    )

    # Scenario 3: Turn 2 after repro failure (mix candidate failure and invalid-on-base repro).
    use_weak_repro = (task_index % 3) == 0
    if use_weak_repro:
        t_status = TesterStatus.REPRO_DID_NOT_FAIL_ON_BASE
        t_summary = (
            "Invalid repro script: reproduction script exited 0 on unmodified base_commit. "
            "Need tighter reproduction targeting the exact issue path and re-verify candidate."
        )
    else:
        t_status = TesterStatus.REPRO_FAILED_ON_CANDIDATE
        t_summary = (
            "Repro failed on base_commit as expected, but still failed on candidate (exit 1): "
            "root cause only partially addressed; edge case still triggers original failure."
        )

    view_repro = {
        "turn": 1,
        "diagnosis": "Initial localization and candidate patch attempt.",
        "dag_valid": True,
        "error_type": TopologyErrorType.NONE.value,
        "error_detail": None,
        "roles_run": [role.value for role in prior_roles],
        "node_reports": prior_reports,
        "tester_status": t_status.value,
        "tester_summary": t_summary,
        "diff_stat": prior_diff_stat,
    }
    ctx_t2_repro = _build_main_context(
        task=task,
        turn=2,
        prior_roles=prior_roles,
        history_views=[view_repro],
        diff_stat=prior_diff_stat,
        tokens_remaining=max(2048, budget // 2),
        max_turns=settings.max_turns,
    )
    spec_t2_repro = SyntheticPromptSpec(
        instance_id=task.instance_id,
        scenario="turn2_repro_failure",
        episode_id=f"syn-{task.instance_id}-t2-repro",
        turn=2,
        difficulty=task.difficulty,
        prior_roles=prior_roles,
        visible_context=ctx_t2_repro,
        teacher_instruction=_teacher_guidance(
            turn=2,
            difficulty=task.difficulty,
            prior_roles=prior_roles,
            scenario="turn2_repro_failure",
        ),
    )
    return spec_t1, spec_t2_reg, spec_t2_repro


def _generate_one_sample(
    spec: SyntheticPromptSpec,
    teacher: Model,
    *,
    max_tokens: int = 512,
    max_retries: int = 2,
) -> tuple[SFTSample, int, int]:
    """Query teacher API for one scenario, retrying with explicit validator errors if invalid."""
    n_max = DIFFICULTY_NODE_CAP[spec.difficulty]
    prompt_tokens = 0
    completion_tokens = 0
    feedback = ""
    last_text = ""

    for _attempt in range(max_retries + 1):
        user_msg = f"{spec.visible_context}\n\n{spec.teacher_instruction}"
        if feedback:
            user_msg += f"\n\n[Previous output was rejected: {feedback}. Fix and output again.]"
        reply = teacher.reply(MAIN_PROMPT, user_msg, max_tokens)
        prompt_tokens += reply.input_tokens
        completion_tokens += reply.output_tokens
        last_text = reply.text.strip()

        validation = parse_and_validate_dag(last_text, turn=spec.turn, prior_roles=spec.prior_roles)
        if not validation.yaml_parsed:
            feedback = f"YAML parse error: {validation.error_detail}"
            continue
        if not validation.dag_valid or validation.dag is None:
            feedback = f"DAG validation error: {validation.error_detail}"
            continue
        if validation.dag.num_nodes > n_max:
            feedback = f"node count {validation.dag.num_nodes} exceeds cap N_max={n_max}"
            continue
        break

    sample = SFTSample(
        source="synthetic",
        instance_id=spec.instance_id,
        episode_id=spec.episode_id,
        turn=spec.turn,
        difficulty=spec.difficulty,
        prior_roles=spec.prior_roles,
        visible_context=spec.visible_context,
        target_output=last_text,
        score_status="not_executed",
        grade=None,
    )
    return sample, prompt_tokens, completion_tokens


def _load_existing_raw(path: Path) -> dict[str, SFTSample]:
    if not path.exists():
        return {}
    by_episode: dict[str, SFTSample] = {}
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = SFTSample.model_validate_json(line)
            by_episode[sample.episode_id] = sample
    return by_episode


def _append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def render_audit_markdown(audit_samples: Sequence[SFTSample]) -> str:
    """Render the 10% deterministic audit subset into a compact Markdown human-review sheet."""
    lines = [
        "# Stage 4 · 合成 SFT 样本 10% 人工抽检清单",
        "",
        (
            f"- 抽检总数：**{len(audit_samples)} 条**"
            "（全部 `source=synthetic`, `score_status=not_executed`）"
        ),
        (
            "- 复核要点：① 诊断是否贴合 Issue / 上轮报错；"
            "② 节点数符合难度上限且角色分工合理；③ 无难度标签或参考补丁泄漏。"
        ),
        "",
    ]
    for idx, sample in enumerate(audit_samples, 1):
        ctx = json.loads(sample.visible_context)
        issue = ctx.get("issue", {})
        repo = issue.get("repo", "")
        raw_excerpt = " ".join(str(issue.get("problem_statement", "")).split())[:260]
        summary = raw_excerpt.replace("```", "'''").replace("~~~", "'''")
        hist = ctx.get("history_views") or []
        prev_status = hist[-1].get("tester_status") if hist else "N/A (Turn 1)"
        n_max = DIFFICULTY_NODE_CAP[sample.difficulty]
        lines.extend(
            [
                (
                    f"## {idx}. `{sample.instance_id}` · Turn {sample.turn} · "
                    f"`{sample.difficulty.value}` (`N_max={n_max}`)"
                ),
                f"- **Repo**: `{repo}` | **Episode**: `{sample.episode_id}` | "
                f"**上轮状态**: `{prev_status}` | **人工结论**: `[ ] 通过  [ ] 驳回`",
                f"- **题面摘录**: {summary}...",
                "",
                "~~~~text",
                sample.target_output,
                "~~~~",
                "",
            ]
        )
    return "\n".join(lines)


def generate_synthetic_sft_dataset(
    tasks: Sequence[TaskSpec],
    *,
    teacher: Model,
    output_dir: Path,
    harness: HarnessSettings | None = None,
    max_tokens: int = 512,
    max_retries: int = 2,
    max_workers: int = 4,
    audit_ratio: float = 0.10,
    audit_seed: int = 42,
    resume: bool = True,
) -> tuple[SFTFilterReport, dict[str, object]]:
    """Generate ~300 container-free synthetic SFTSamples, apply 5-stage sieve, and export audit."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_path = output_dir / "sft_synthetic_raw.jsonl"
    filtered_path = output_dir / "sft_synthetic_filtered.jsonl"
    audit_jsonl_path = output_dir / "sft_synthetic_audit_10pct.jsonl"
    audit_md_path = output_dir / "sft_synthetic_audit_10pct.md"
    summary_path = output_dir / "sft_synthetic_summary.json"

    specs: list[SyntheticPromptSpec] = []
    for idx, task in enumerate(tasks):
        specs.extend(build_synthetic_scenarios_for_task(task, idx, harness=harness))

    existing = _load_existing_raw(raw_path) if resume else {}
    pending = [spec for spec in specs if spec.episode_id not in existing]
    if not resume and raw_path.exists():
        raw_path.unlink()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    generated_now = 0
    api_errors: list[str] = []

    if pending:
        workers = max(1, min(max_workers, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    _generate_one_sample,
                    spec,
                    teacher,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                ): spec
                for spec in pending
            }
            for future in as_completed(future_map):
                spec = future_map[future]
                try:
                    sample, p_tok, c_tok = future.result()
                except Exception as exc:
                    api_errors.append(f"{spec.episode_id}: {exc}")
                    continue
                _append_line(raw_path, sample.model_dump_json())
                existing[sample.episode_id] = sample
                total_prompt_tokens += p_tok
                total_completion_tokens += c_tok
                generated_now += 1

    ordered_raw = [existing[spec.episode_id] for spec in specs if spec.episode_id in existing]
    report = filter_sft_samples(ordered_raw, audit_ratio=audit_ratio, audit_seed=audit_seed)

    with filtered_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in report.kept:
            handle.write(item.model_dump_json() + "\n")
    with audit_jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in report.audit_sample:
            handle.write(item.model_dump_json() + "\n")
    audit_md_path.write_text(render_audit_markdown(report.audit_sample), encoding="utf-8")

    by_diff: dict[str, int] = {d.value: 0 for d in Difficulty}
    by_turn: dict[str, int] = {"1": 0, "2": 0}
    for item in report.kept:
        by_diff[item.difficulty.value] += 1
        by_turn[str(item.turn)] = by_turn.get(str(item.turn), 0) + 1

    summary: dict[str, object] = {
        "teacher_model": teacher.name,
        "tasks_total": len(tasks),
        "scenarios_planned": len(specs),
        "raw_total": len(ordered_raw),
        "generated_this_run": generated_now,
        "api_errors": api_errors,
        "kept_total": len(report.kept),
        "synthetic_count": report.synthetic_count,
        "real_run_count": report.real_run_count,
        "rejected_by_stage": report.rejected_by_stage,
        "kept_by_difficulty": by_diff,
        "kept_by_turn": by_turn,
        "audit_sample_count": len(report.audit_sample),
        "prompt_tokens_this_run": total_prompt_tokens,
        "completion_tokens_this_run": total_completion_tokens,
        "outputs": {
            "raw_jsonl": str(raw_path),
            "filtered_jsonl": str(filtered_path),
            "audit_jsonl": str(audit_jsonl_path),
            "audit_markdown": str(audit_md_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report, summary
