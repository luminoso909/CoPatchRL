"""Configured evaluation, resume, retry accounting and frozen reporting policy."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from copatch_rl.evaluation.command import run_evaluation
from copatch_rl.evaluation.conditions import Condition
from copatch_rl.evaluation.metrics import TaskRecord, paired_family_bootstrap, summarize
from copatch_rl.evaluation.reports import write_comparison_report
from copatch_rl.evaluation.runner import Journal, Outcome, Runner, evaluation_lock


def condition():
    budget = dict(
        max_main_steps=4,
        max_sub_calls=2,
        max_public_tests=2,
        max_code_revisions=2,
        max_generated_tokens=100,
        wall_time_seconds=30,
    )
    model = dict(
        model_revision="fixture", prompt_hash="p", temperature=0, output_limit=8, log_version="1"
    )
    task = dict(
        task_id="t",
        snapshot_hash="hash",
        public_suite_hash="public",
        private_suite_hash="host",
        allowed_files=["solution.py"],
        image_digest="image",
    )
    return Condition(
        group="C",
        layer="function",
        mode="Local",
        offline=True,
        main_base="random",
        tokenizer="tok",
        main_lora="sft",
        sft_origin="sft",
        sub_models={role: model for role in ("planner", "coder", "reviewer")},
        tools=["submit"],
        tool_schema_hash="tools",
        budget=budget,
        tasks=[task],
        seeds=[1],
        harness_version="h",
        test_interface_version="t",
        error_rules_hash="e",
        termination_hash="end",
        grader_version="g",
        statistics_hash="s",
        decoding_hash="d",
        entry=dict(
            owner="B", reference="fixture", kind="dynamic", availability="mock", evidence=None
        ),
    )


def test_attempt_identity_resume_and_all_retry_costs(tmp_path):
    calls = []

    def harness(c, task, seed, attempt):
        calls.append(attempt.attempt)
        return Outcome(
            "snapshot",
            task.snapshot_hash,
            "SUBMITTED",
            2.0,
            False,
            episode_id=f"ep-{attempt.attempt}",
            initial_pass=False,
            public_pass=True,
        )

    grades = iter(["INFRA_ERROR", "SUCCESS"])
    path = tmp_path / "journal.jsonl"
    runner = Runner(
        harness=lambda *args: None,
        attempt_harness=harness,
        grader=lambda *args: next(grades),
        journal=Journal(path),
        max_attempts=2,
    )
    report = runner.run(condition(), "run")
    assert calls == [0, 1]
    assert report.cost == 4 and report.rows[0].cost == 4 and report.total_attempts == 2
    assert report.rows[0].task_record("family").initial_pass is False
    resumed = Runner(
        harness=lambda *args: pytest.fail("repeated finished attempt"),
        grader=lambda *args: "SUCCESS",
        journal=Journal(path),
        max_attempts=2,
    )
    assert resumed.run(condition(), "run").cost == 4


def test_unknown_retry_cost_remains_unknown(tmp_path):
    calls = []

    def harness(c, task, seed, attempt):
        calls.append(attempt.attempt)
        return Outcome(
            "snapshot",
            task.snapshot_hash,
            "SUBMITTED",
            None if attempt.attempt == 0 else 2.0,
            False,
        )

    grades = iter(["INFRA_ERROR", "SUCCESS"])
    report = Runner(
        harness=lambda *args: None,
        attempt_harness=harness,
        grader=lambda *args: next(grades),
        journal=Journal(tmp_path / "j"),
        max_attempts=2,
    ).run(condition(), "run")
    assert report.cost is None and report.rows[0].cost is None


def test_journal_partial_tail_can_be_repaired_before_new_append(tmp_path):
    path = tmp_path / "journal"
    journal = Journal(path)
    runner = Runner(
        harness=lambda c, t, s: Outcome(None, t.snapshot_hash, "TIMEOUT", None, False),
        grader=lambda *args: "SUCCESS",
        journal=journal,
    )
    runner.run(condition(), "first")
    with path.open("ab") as stream:
        stream.write(b'{"interrupted":')
    resumed = Runner(harness=runner._harness, grader=lambda *args: "SUCCESS", journal=Journal(path))
    resumed.run(condition(), "second")
    assert len(Journal(path).rows()) == 2
    with path.open("ab") as stream:
        stream.write(b'{"corrupt":true}\n')
    with pytest.raises(ValueError):
        Journal(path)


def test_stale_journal_instances_preserve_other_writers(tmp_path):
    path = tmp_path / "journal"
    first, stale = Journal(path), Journal(path)

    def harness(c, t, s):
        return Outcome(None, t.snapshot_hash, "TIMEOUT", None, False)

    for journal, run_id in ((first, "first"), (stale, "second")):
        Runner(harness=harness, grader=lambda *args: "SUCCESS", journal=journal).run(
            condition(), run_id
        )
    assert [row.attempt.run_id for row in Journal(path).rows()] == ["first", "second"]


def test_bootstrap_validates_pair_identity_and_keeps_infra_denominator():
    good = TaskRecord("t", "family", 1, "SUCCESS", None, True)
    missing = replace(good, status="INFRA_ERROR", final_pass=None)
    assert paired_family_bootstrap([missing], [good], draws=10) == (1.0, 1.0, 1.0)
    for left, right in (
        ([good, good], [good]),
        ([good], [replace(good, family="other")]),
        ([good, replace(good, seed=2)], [good, replace(good, seed=2)]),
    ):
        with pytest.raises(ValueError):
            paired_family_bootstrap(left, right)


def test_multiseed_counts_and_layer_mode_reports(tmp_path):
    rows = [
        TaskRecord("t", "family", seed, "SUCCESS", None, True, layer="function", mode="Local")
        for seed in (1, 2)
    ]
    summary = summarize(rows)
    assert (summary.source_tasks, summary.tasks, summary.seeds) == (1, 2, 2)
    paths = write_comparison_report(tmp_path, {"C": rows}, mock=True)
    payload = json.loads(paths["comparison"].read_bytes())
    assert len(payload["strata"]) == 2
    assert "SYNTHETIC / MOCK" in paths["figure"].read_text()


def test_configured_command_writes_reports_and_resumes_without_calls(tmp_path):
    c = condition()
    (tmp_path / "condition.json").write_text(c.model_dump_json())
    for name in ("task.json", "host.json", "runtime.toml"):
        (tmp_path / name).write_text("fixture")
    config = {
        "run_id": "eval",
        "output_dir": "outputs",
        "provenance": "synthetic",
        "tasks": [{"task_id": "t", "task": "task.json", "grader": "host.json", "family": "f"}],
        "conditions": [{"path": "condition.json", "runtime": "runtime.toml"}],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    calls = []

    def build(tasks, runtime, graders, artifacts, run_id):
        assert isinstance(tasks["t"], Path) and runtime.name == "runtime.toml"

        def harness(condition, entry, seed, attempt):
            calls.append(attempt.key)
            return Outcome(
                "snap",
                entry.snapshot_hash,
                "SUBMITTED",
                0.0,
                False,
                initial_pass=False,
                public_pass=True,
            )

        return harness, lambda *args: "SUCCESS"

    result = run_evaluation(path, build_evaluation=build)
    assert len(calls) == 1
    with evaluation_lock(tmp_path / "outputs" / "eval" / ".evaluation.lock"):
        with pytest.raises(RuntimeError, match="already active"):
            run_evaluation(path, build_evaluation=build)
    assert len(calls) == 1
    assert run_evaluation(path, build_evaluation=build) == result
    assert len(calls) == 1
    summary = json.loads(Path(result["reports"][0]["files"]["summary"]).read_bytes())
    assert summary["summary"]["fix_rate"] == 1 and summary["mock"]
    protocol = json.loads(Path(result["reports"][0]["files"]["protocol"]).read_bytes())
    assert protocol["protocol"] == c.model_dump(mode="json")
    assert protocol["protocol_dropped_keys"] == []
    (tmp_path / "runtime.toml").write_text("changed")
    with pytest.raises(ValueError, match="inputs changed"):
        run_evaluation(path, build_evaluation=build)


def test_paired_report_has_ci_only_with_independent_families(tmp_path):
    left = [
        TaskRecord("t1", "f1", 1, "TEST_FAILED", None, False, layer="repo", mode="Local"),
        TaskRecord("t2", "f2", 1, "TEST_FAILED", None, False, layer="repo", mode="Local"),
    ]
    right = [replace(row, status="SUCCESS", final_pass=True) for row in left]
    path = write_comparison_report(tmp_path, {"C": left, "D": right}, mock=True)["comparison"]
    paired = json.loads(path.read_bytes())["paired_d_minus_c"][0]
    assert (paired["delta"], paired["ci_low"], paired["ci_high"]) == (1, 1, 1)
    path = write_comparison_report(tmp_path, {"C": left[:1], "D": right[:1]}, mock=True)[
        "comparison"
    ]
    paired = json.loads(path.read_bytes())["paired_d_minus_c"][0]
    assert paired["delta"] == 1 and paired["ci_low"] is None
