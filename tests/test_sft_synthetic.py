"""Offline Mock tests for Step 2.5 container-free synthetic SFT augmentation and audit export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from copatch_rl.contracts import Difficulty, TaskSpec
from copatch_rl.models.project import Reply
from copatch_rl.sft_synth import (
    build_synthetic_scenarios_for_task,
    generate_synthetic_sft_dataset,
)


def _sample_tasks() -> list[TaskSpec]:
    return [
        TaskSpec(
            instance_id=f"getmoto__moto-{i}",
            repo="getmoto/moto",
            base_commit=f"{i:040x}",
            problem_statement=f"Issue {i}: fix Moto response serialization bug.",
            split="sft_synthetic",
            source="swe_gym_lite" if diff == Difficulty.EASY else "swe_gym",
            image_tag=None,
            difficulty=diff,
            difficulty_basis="patch_size",
            reference_patch="SECRET_GOLD_PATCH_DO_NOT_LEAK",
            fail_to_pass=("tests/test_secret_f2p.py::test_bug",),
            pass_to_pass=("tests/test_secret_p2p.py::test_ok",),
        )
        for i, diff in enumerate(
            (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD, Difficulty.EASY), 1
        )
    ]


class _MockTeacherAPI:
    name = "mock-deepseek-chat"

    def __init__(self, *, fail_first_once: bool = True) -> None:
        self.calls = 0
        self._fail_first_once = fail_first_once

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        self.calls += 1
        if self._fail_first_once and self.calls == 1:
            # First call deliberately returns unparseable YAML to exercise retry with feedback.
            return Reply("diagnosis: broken\nnot valid yaml", self.name, 50, 10)

        ctx_line = user.split("\n\n[Teacher Offline Guidance", 1)[0]
        ctx = json.loads(ctx_line)
        turn = ctx["turn"]
        prior = set(ctx["executed_prior_roles"])

        if turn == 1:
            if "at most 3 agents" in user:
                text = (
                    "diagnosis: Concise bug, route S->C->T.\n"
                    "```yaml\nsteps:\n"
                    "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
                    "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
                    "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
                )
            elif "at most 4 agents" in user:
                text = (
                    "diagnosis: Medium scope, route S->P->C->T.\n"
                    "```yaml\nsteps:\n"
                    "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
                    "  - step: 2\n    agents:\n      - agent: planner\n        ref: [searcher]\n"
                    "  - step: 3\n    agents:\n      - agent: coder\n        ref: [planner]\n"
                    "  - step: 4\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
                )
            else:
                text = (
                    "diagnosis: Multi-file hard issue, parallel P+R after S.\n"
                    "```yaml\nsteps:\n"
                    "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
                    "  - step: 2\n    agents:\n"
                    "      - agent: planner\n        ref: [searcher]\n"
                    "      - agent: reviewer\n        ref: [searcher]\n"
                    "  - step: 3\n    agents:\n"
                    "      - agent: coder\n        ref: [planner, reviewer]\n"
                    "  - step: 4\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
                )
        else:
            if "at most 3 agents" in user:
                ref_c = "[prev.coder]" if "coder" in prior else "[]"
                text = (
                    "diagnosis: Easy Turn 2 review then patch.\n"
                    "```yaml\nsteps:\n"
                    f"  - step: 1\n    agents:\n      - agent: reviewer\n        ref: {ref_c}\n"
                    "  - step: 2\n    agents:\n      - agent: coder\n        ref: [reviewer]\n"
                    "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
                )
            else:
                ref_c = "[prev.coder]" if "coder" in prior else "[]"
                coder_refs = (
                    "[searcher, reviewer, prev.planner]"
                    if "planner" in prior
                    else "[searcher, reviewer]"
                )
                text = (
                    "diagnosis: Parallel S+R to diagnose Turn 1 failure.\n"
                    "```yaml\nsteps:\n"
                    "  - step: 1\n    agents:\n"
                    "      - agent: searcher\n        ref: []\n"
                    f"      - agent: reviewer\n        ref: {ref_c}\n"
                    "  - step: 2\n    agents:\n"
                    f"      - agent: coder\n        ref: {coder_refs}\n"
                    "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
                )
        return Reply(text, self.name, 120, 80)

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        return [self.reply(s, u, max_tokens) for s, u in prompts]


def test_synthetic_visible_context_is_leak_free_and_matches_agent_schema() -> None:
    task = _sample_tasks()[0]
    scenarios = build_synthetic_scenarios_for_task(task, task_index=0)
    assert len(scenarios) == 3
    assert [s.turn for s in scenarios] == [1, 2, 2]

    expected_keys = {
        "turn",
        "max_turns",
        "issue",
        "executed_prior_roles",
        "history_views",
        "diff_stat",
        "tokens_remaining",
    }
    for spec in scenarios:
        # Strict privacy guarantee: no gold patch, hidden tests, or difficulty in visible_context.
        assert "SECRET_GOLD_PATCH_DO_NOT_LEAK" not in spec.visible_context
        assert "test_secret_f2p" not in spec.visible_context
        assert "test_secret_p2p" not in spec.visible_context
        assert '"difficulty"' not in spec.visible_context

        parsed = json.loads(spec.visible_context)
        assert set(parsed.keys()) == expected_keys
        assert set(parsed["issue"].keys()) == {
            "instance_id",
            "repo",
            "base_commit",
            "problem_statement",
        }


def test_generate_synthetic_sft_retries_resumes_filters_and_exports_audit(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    teacher = _MockTeacherAPI(fail_first_once=True)
    out_dir = tmp_path / "syn_out"

    report1, summary1 = generate_synthetic_sft_dataset(
        tasks,
        teacher=teacher,
        output_dir=out_dir,
        max_workers=1,
        max_retries=2,
        audit_ratio=0.10,
        audit_seed=42,
        resume=True,
    )
    # 4 tasks * 3 scenarios = 12 samples; +1 retry on first broken YAML = 13 calls.
    assert teacher.calls == 13
    assert summary1["scenarios_planned"] == 12
    assert summary1["kept_total"] == 12
    assert summary1["synthetic_count"] == 12
    assert summary1["real_run_count"] == 0
    assert summary1["api_errors"] == []
    assert all(count == 0 for count in report1.rejected_by_stage.values())
    assert len(report1.audit_sample) == 2  # ceil(12 * 0.10) == 2
    assert all(
        sample.source == "synthetic"
        and sample.score_status == "not_executed"
        and sample.grade is None
        for sample in report1.kept
    )

    audit_md = (out_dir / "sft_synthetic_audit_10pct.md").read_text(encoding="utf-8")
    assert "人工抽检清单" in audit_md
    assert "N_max=" in audit_md

    # Resuming must skip all 12 already-generated scenarios (0 new API calls).
    calls_before = teacher.calls
    report2, summary2 = generate_synthetic_sft_dataset(
        tasks,
        teacher=teacher,
        output_dir=out_dir,
        max_workers=2,
        resume=True,
    )
    assert teacher.calls == calls_before
    assert summary2["generated_this_run"] == 0
    assert len(report2.kept) == 12


def test_generate_sft_synthetic_cli_help() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate_sft_synthetic.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
