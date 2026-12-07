"""Offline export checks. No private archive is needed for these tests."""

import json
import runpy
from pathlib import Path

import pytest

export = runpy.run_path(str(Path(__file__).parents[1] / "scripts/export_wave5_dags.py"))

PLAN = """diagnosis: inspect the previous failure
```yaml
steps:
  - step: 1
    agents:
      - {agent: searcher, ref: []}
      - {agent: reviewer, ref: [prev.coder, prev.tester]}
  - step: 2
    agents:
      - {agent: coder, ref: [searcher, reviewer]}
  - step: 3
    agents:
      - {agent: tester, ref: [coder]}
```"""


def test_parallel_plan_preserves_current_and_previous_edges_even_when_rejected() -> None:
    turn = dict(raw_output=PLAN, yaml_parsed=True, dag_valid=False)
    assert export["render_plan"](turn) == "S[] + R[prev.C,prev.T] → C[S,R] → T[C]"


def test_call_boundaries_and_partial_completion() -> None:
    broken = "diagnosis: cut off\n```yaml\nsteps:"
    turns = [
        dict(turn=1, raw_output=broken, yaml_parsed=False, dag_valid=False, completed_roles=None),
        dict(
            turn=2, raw_output=PLAN, yaml_parsed=True, dag_valid=True, completed_roles=["searcher"]
        ),
    ]
    events = [
        dict(kind="model", role="main", input_tokens=5, output_tokens=1),
        dict(kind="dag_validation", turn=1, dag_valid=False),
        dict(kind="model", role="main", input_tokens=6, output_tokens=2),
        dict(kind="dag_validation", turn=2, dag_valid=True),
        dict(kind="model", role="searcher", input_tokens=9, output_tokens=1),
        dict(kind="model", role="reviewer", input_tokens=2, output_tokens=1),
        dict(kind="model", role="searcher", input_tokens=3, output_tokens=2),
    ]
    enriched = export["enrich_turns"](turns, events)
    row = export["flatten"]({"turns": enriched})
    assert row["t1_raw_output"] == broken
    assert row["t1_tokens"] == 6 and row["t1_dag_valid"] == 0
    assert row["t2_tokens"] == 26
    assert json.loads(row["t2_role_tokens"]) == dict(main=8, searcher=15, reviewer=3)
    assert json.loads(row["t2_called_roles"]) == ["searcher", "reviewer"]
    assert json.loads(row["t2_completed_roles"]) == ["searcher"]
    assert row["t3_dag_valid"] is None
    with pytest.raises(ValueError, match="Unassigned"):
        export["enrich_turns"](turns, events + [events[0]])


def test_regrade_uses_last_record_and_detects_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "episodes.jsonl"
    path.write_text('{"instance_id":"x","resolved":true}\n{"instance_id":"x","resolved":false}\n')
    assert not export["latest_episodes"](path)["x"]["resolved"]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export["check_hash"](path, "0" * 64)


def test_case_extract_keeps_only_requested_groups_and_escapes_raw_output() -> None:
    turn = dict(
        turn=1,
        plan="C[]",
        dag_valid=False,
        error_type="dag_rule_error",
        role_tokens={},
        completed_roles=[],
        tokens=0,
        tester_status="not_run",
        error_detail=None,
        raw_output="<script>untrusted</script>",
    )
    rows = [
        dict(
            instance_id=i,
            group=g,
            number=1,
            difficulty="hard",
            resolved=0,
            manual=0,
            total_tokens=0,
            turns=[turn],
            episode_id="example",
            receipt="EMPTY_PATCH",
            ended_by="MAX_TURNS_REACHED",
        )
        for i in (*export["CASES"], "other-task")
        for g in export["GROUPS"].values()
    ]
    result = export["markdown"](rows, cases=True)
    assert "other-task" not in result and "|B1|" not in result and "|B2|" not in result
    assert result.count("&lt;script&gt;untrusted&lt;/script&gt;") == 12
