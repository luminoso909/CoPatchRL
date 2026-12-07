import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from copatch_rl.agent import EpisodeMemory, Journal, _execute_dag_turn
from copatch_rl.contracts import ExperimentGroup, TesterStatus
from copatch_rl.dag import fixed_dag_for_group
from copatch_rl.execution.project import RepoWorkspace
from copatch_rl.models.project import DeepSeek, Reply
from copatch_rl.training.config import HarnessSettings


def test_deepseek_tokenizer_framing_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused")
    path = tmp_path / "tokenizer.json"
    monkeypatch.setenv("COPATCH_DEEPSEEK_TOKENIZER", str(path))
    with pytest.warns(UserWarning, match="reserving UTF-8 bytes"):
        worker = DeepSeek(json_output=True)
    assert worker.count_tokens("数据", "abc") == 6 + 3 + 32
    worker._tokenizer = MagicMock()
    worker._tokenizer.encode.return_value.ids = [1, 2]
    assert worker.count_tokens("sys", "usr") == 2 + 2 + 32
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        DeepSeek(json_output=True)


def test_parallel_search_yields_to_coder_and_tester(tmp_path: Path):
    class Model:
        name = "budget-test"

        def count_tokens(self, system, user):
            return 10

        def reply(self, system, user, max_tokens):
            # The leading roles try to keep exploring beyond their shared allowance.
            if "You are searcher" in system or "You are reviewer" in system:
                action = dict(tool="Read", path="a.py")
            else:
                action = dict(tool="finish", report="no repro")
            return Reply(json.dumps(action), self.name, 10, min(5, max_tokens))

    workspace = MagicMock(spec=RepoWorkspace)
    workspace.diff_stat.return_value = ""
    workspace.read_file.return_value = "1: line"
    j = Journal(tmp_path, task_token_budget=80)
    _, status, _ = _execute_dag_turn(
        dag=fixed_dag_for_group(ExperimentGroup.B0, 2),
        turn=2,
        issue_card={},
        workspace=workspace,
        sub_model=Model(),
        journal=j,
        memory=EpisodeMemory(),
        settings=HarnessSettings(sub_max_tokens=15),
        default_regression_cmd=None,
    )
    events = list(map(json.loads, j.path.read_text().splitlines()))
    roles = {e["role"] for e in events if e["kind"] == "model"}
    assert {"coder", "tester"} <= roles
    assert any(e["kind"] == "sub_budget_yield" for e in events)
    assert any(
        e["kind"] == "budget_admission" and e["output_limit"] == 0 and e["protected"] == 48
        for e in events
    )
    assert status == TesterStatus.NOT_RUN
    assert j.total_tokens_used <= j.task_token_budget
