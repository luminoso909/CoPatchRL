import json
from pathlib import Path

import pytest

from copatch_rl.agent import EpisodeMemory, Journal, _run_sub_agent
from copatch_rl.contracts import Role, TesterStatus
from copatch_rl.dag import DAGNode
from copatch_rl.execution.project import RepoWorkspace, run_tester_verification
from copatch_rl.training.config import HarnessSettings
from tests.test_project_agent import RoleScriptedModel, _make_repo_and_task


def test_last_step_can_edit_and_handoff_actual_diff(tmp_path: Path) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(tmp_path / "episode", origin, task.base_commit, use_docker=False)
    model = RoleScriptedModel(
        {
            "coder": [
                *(
                    {"tool": "Read", "path": "calc.py", "offset": i, "limit": 1}
                    for i in range(1, 6)
                ),
                {"tool": "Edit", "path": "calc.py", "old_string": "a - b", "new_string": "a + b"},
            ]
        }
    )
    journal = Journal(ws.root)
    result = _run_sub_agent(
        node=DAGNode(Role.CODER),
        turn=1,
        issue_card={},
        workspace=ws,
        sub_model=model,
        journal=journal,
        memory=EpisodeMemory(),
        turn_reports={},
        settings=HarnessSettings(),
    )
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert len([e for e in events if e["kind"] == "tool_call" and e["tool"] == "Read"]) == 4
    assert "Delivery step accepts" in model.seen_prompts["coder"][-1]
    assert "+    return a + b" in result.report and "calc.py:1" in result.report
    assert "Stopped at step limit" in result.report


def test_missing_script_is_not_run(tmp_path: Path) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(tmp_path / "episode", origin, task.base_commit, use_docker=False)
    report = run_tester_verification(ws, repro_script="   ")
    assert report.status == TesterStatus.NOT_RUN
    assert report.base_result is report.candidate_result is None


@pytest.mark.parametrize(
    ("last", "accepted"),
    [
        ({"type": "json_object", "repro_script": "assert False"}, True),
        ({"tool": "Read", "repro_script": "assert False"}, False),
        ({"type": "json_object", "repro_script": "   "}, False),
        ('{"repro_script": "assert False"}\n{"tool": "Read"}', False),
    ],
)
def test_tester_implicit_finish_only_on_unambiguous_last_step(
    tmp_path: Path, last: dict[str, str] | str, accepted: bool
) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(tmp_path / "episode", origin, task.base_commit, use_docker=False)
    early = {"repro_script": "assert False"}
    model = RoleScriptedModel({"tester": [early, early, early, last]})
    journal = Journal(ws.root)
    output = _run_sub_agent(
        node=DAGNode(Role.TESTER),
        turn=1,
        issue_card={},
        workspace=ws,
        sub_model=model,
        journal=journal,
        memory=EpisodeMemory(),
        turn_reports={},
        settings=HarnessSettings(),
    )
    assert len(model.seen_prompts["tester"]) == 4
    assert output.repro_script == ("assert False" if accepted else "")
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert any(e.get("implicit_finish") for e in events) is accepted
