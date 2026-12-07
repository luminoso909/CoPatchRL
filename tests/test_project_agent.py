import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from copatch_rl import cli, tools
from copatch_rl.agent import (
    EpisodeMemory,
    Journal,
    _run_sub_agent,
    _worker_history,
    _worker_prompt,
    run_episode,
)
from copatch_rl.contracts import (
    Difficulty,
    ErrorCode,
    ExperimentGroup,
    GraderResult,
    Role,
    RunConfig,
    SFTSample,
    TaskSpec,
    TesterStatus,
    TopologyErrorType,
)
from copatch_rl.dag import DAGNode
from copatch_rl.execution.project import RepoWorkspace, run_local_command
from copatch_rl.models.project import CompatibleAPI, DeepSeek, Reply, VLLMClient
from copatch_rl.training.config import HarnessSettings
from copatch_rl.training.reward import reward_episode


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _make_repo_and_task(root: Path) -> tuple[Path, TaskSpec]:
    repo = root / "origin_repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@copatch.local")
    _git(repo, "config", "user.name", "CoPatch Test")
    (repo / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    (repo / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_mul():\n    assert mul(2, 5) == 10\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "buggy base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    task = TaskSpec(
        instance_id="demo__calc-1",
        repo="demo/calc",
        base_commit=base_sha,
        problem_statement="Fix add(a, b) so it returns a + b without breaking mul(a, b).",
        split="dev",
        source="local_fixture",
        difficulty=Difficulty.MEDIUM,
        difficulty_basis="fixture",
        reference_patch="SECRET_REF_PATCH_MARKER",
        fail_to_pass=("SECRET_F2P_TEST_NAME",),
        pass_to_pass=("SECRET_P2P_TEST_NAME",),
    )
    return repo, task


class RoleScriptedModel:
    """Thread-safe scripted model dispatching per-role response queues by prompt role."""

    def __init__(self, scripts: dict[str, list[object]], *, name: str = "scripted-8b") -> None:
        self.name = name
        self.queues = {role: iter(items) for role, items in scripts.items()}
        self.seen_prompts: dict[str, list[str]] = defaultdict(list)

    def count_tokens(self, system: str, user: str) -> int:
        return 10

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        parsed = yaml.safe_load(user.split("\n## Steps\n", 1)[0])
        role = str(parsed.get("role", "main"))
        self.seen_prompts[role].append(user)
        answer = next(self.queues[role])
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return Reply(text, self.name, 10, 5)

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        return [self.reply(s, u, max_tokens) for s, u in prompts]


def test_worker_history_keeps_source_for_edit_retry_and_logs_full_results(tmp_path: Path) -> None:
    workspace = MagicMock(spec=RepoWorkspace)
    workspace.diff_stat.return_value = ""
    paths = [f"src/module_{i}.py" for i in range(250)]
    source = "12: " + "x" * 1000 + '\n13:     return "exact_text"'
    workspace.glob.return_value = paths
    workspace.read_file.return_value = source
    workspace.edit_file.side_effect = [ValueError("no match"), None]
    edit = {"tool": "Edit", "path": "a.py", "old_string": "exact_text", "new_string": "new"}
    calls = [
        {"tool": "Glob", "pattern": "**/*.py"},
        {"tool": "Read", "path": "a.py"},
        edit,
        edit,
        {"tool": "finish", "report": "done"},
    ]
    model = RoleScriptedModel({"coder": calls})
    journal = Journal(tmp_path)
    _run_sub_agent(
        node=DAGNode(Role.CODER),
        turn=1,
        issue_card={},
        workspace=workspace,
        sub_model=model,
        journal=journal,
        memory=EpisodeMemory(),
        turn_reports={},
        settings=HarnessSettings(),
    )
    prompts = model.seen_prompts["coder"]
    first, search, _, retry, done = prompts
    assert len({p.split("\n## Steps\n")[0] for p in prompts}) == 1
    assert "\nstep=" not in first
    assert retry.count("src/module_") < search.count("src/module_") < len(paths)
    assert "path=a.py" in retry and '\n    return "exact_text"' in retry
    assert "no match" in retry
    assert "exact_text" not in done
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert next(e["output"] for e in events if e["kind"] == "tool_call") == "\n".join(paths)
    assert [e["prompt"] for e in events if e["kind"] == "model"] == prompts
    assert journal.total_tokens_used == len(calls) * 15


@pytest.mark.parametrize("finish", [False, True])
def test_search_hands_off_real_locations(tmp_path: Path, finish: bool) -> None:
    workspace = MagicMock(spec=RepoWorkspace)
    workspace.diff_stat.return_value = ""
    workspace.grep.return_value = "calc.py:12:def add(a, b):"
    workspace.glob.return_value = []
    settings = HarnessSettings()
    calls = [{"tool": "Grep", "pattern": "add"}] * (settings.inner_step_limits.searcher - 1)
    last = {"tool": "finish", "report": "Unsure"} if finish else {"tool": "Glob", "pattern": "*.py"}
    model = RoleScriptedModel({"searcher": [*calls, last]})
    result = _run_sub_agent(
        node=DAGNode(Role.SEARCHER),
        turn=1,
        issue_card={},
        workspace=workspace,
        sub_model=model,
        journal=Journal(tmp_path),
        memory=EpisodeMemory(),
        turn_reports={},
        settings=settings,
    )
    assert result.report.count("calc.py:12:def add(a, b):") == 1
    workspace.grep.assert_called_once()
    retry = model.seen_prompts["searcher"][2]
    assert "pattern=add" in retry and "Duplicate request blocked" in retry


def test_duplicate_reads_reset_only_after_successful_edit(tmp_path: Path) -> None:
    workspace = MagicMock(spec=RepoWorkspace)
    workspace.diff_stat.return_value = ""
    workspace.read_file.return_value = '1:     print("ok")'
    workspace.edit_file.side_effect = [ValueError("no match"), None]
    read = {"tool": "Read", "path": "a.py"}
    edit = {"tool": "Edit", "path": "a.py", "old_string": "a", "new_string": "b"}
    model = RoleScriptedModel({"coder": [read, edit, read, edit, read, {**read, "offset": 2}]})
    journal = Journal(tmp_path)
    _run_sub_agent(
        node=DAGNode(Role.CODER),
        turn=1,
        issue_card={"problem_statement": 'first\r\nsecond "quoted"'},
        workspace=workspace,
        sub_model=model,
        journal=journal,
        memory=EpisodeMemory(),
        turn_reports={},
        settings=HarnessSettings(),
    )
    assert workspace.read_file.call_count == 2  # Final Read is rejected on the delivery step.
    assert workspace.edit_file.call_count == 2
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [e["inner_step"] for e in events if e["kind"] == "duplicate_blocked"] == [3]
    assert 'first\n    second "quoted"' in model.seen_prompts["coder"][0]


def test_multiple_actions_execute_only_first_and_log_skipped(tmp_path: Path) -> None:
    workspace = MagicMock(spec=RepoWorkspace)
    workspace.diff_stat.return_value = ""
    workspace.read_file.return_value = "1: value = 1"
    read = '{"tool":"Read","path":"a.py"}'
    write = '{"tool":"Write","path":"a.py","content":"unsafe guess"}'
    model = RoleScriptedModel(
        {"coder": [write + " trailing prose", read + "\n" + write, {"tool": "finish"}]}
    )
    journal = Journal(tmp_path)
    _run_sub_agent(
        node=DAGNode(Role.CODER),
        turn=1,
        issue_card={},
        workspace=workspace,
        sub_model=model,
        journal=journal,
        memory=EpisodeMemory(),
        turn_reports={},
        settings=HarnessSettings(),
    )
    workspace.read_file.assert_called_once()
    workspace.write_file.assert_not_called()
    events = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [e["count"] for e in events if e["kind"] == "extra_actions_skipped"] == [1]
    assert sum(e["kind"] == "sub_error" for e in events) == 1


def test_worker_history_preserves_bash_status_and_failure_tail() -> None:
    output = "Bash exit 1.\n" + "x" * 2000 + "\nAssertionError"
    history = [{"tool": "Bash", "output": output}]
    shown = _worker_history(history)[0]["output"]
    assert shown.startswith("Bash exit 1.") and shown.endswith("AssertionError")
    assert len(shown) < len(output)
    assert history[0]["output"] == output


def test_worker_prompts_show_only_permitted_tools_with_executable_argument_names() -> None:
    for role in Role:
        if role == Role.MAIN:
            continue
        calls = [
            json.loads(line) for line in _worker_prompt(role).splitlines() if line.startswith("{")
        ]
        assert {call["tool"] for call in calls} == tools.allowed_tools(role)
        for call in calls:
            if call["tool"] in {"Read", "Write", "Edit"}:
                assert call["path"]
            if call["tool"] == "Edit":
                assert call["old_string"] and call["new_string"]


def test_b0_strong_rule_runs_turn1_regression_fail_then_turn2_parallel_early_stop(
    tmp_path: Path,
) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run",
        origin,
        task.base_commit,
        use_docker=False,
        command_runner=run_local_command,
    )

    repro = "from calc import add\nassert add(2, 3) == 5\n"
    sub = RoleScriptedModel(
        {
            "searcher": [
                {"tool": "Glob", "pattern": "*.py"},
                {"tool": "finish", "report": "Found calc.py and test_calc.py"},
                {"tool": "finish", "report": "Confirmed mul is tested in test_calc.py"},
            ],
            "reviewer": [
                {
                    "tool": "finish",
                    "report": "Coder broke mul() in Turn 1; restore a * b in mul().",
                }
            ],
            "coder": [
                # Turn 1: fix add() but accidentally break mul() -> triggers REGRESSION_FAILED!
                {
                    "tool": "Write",
                    "path": "calc.py",
                    "content": (
                        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
                        "def mul(a: int, b: int) -> int:\n    return a + b\n"
                    ),
                },
                {"tool": "finish", "report": "Updated calc.py add and mul"},
                # Turn 2: restore mul() cleanly
                {
                    "tool": "Edit",
                    "path": "calc.py",
                    "old_string": "def mul(a: int, b: int) -> int:\n    return a + b",
                    "new_string": "def mul(a: int, b: int) -> int:\n    return a * b",
                },
                {"tool": "finish", "report": "Restored mul() to a * b"},
            ],
            "tester": [
                {"tool": "finish", "repro_script": repro, "report": "Turn 1 test"},
                {"tool": "finish", "repro_script": repro, "report": "Turn 2 test"},
            ],
        }
    )

    config = RunConfig(experiment_group=ExperimentGroup.B0, policy_version="b0-rule")
    result = run_episode(
        task,
        config,
        ws,
        sub_model=sub,
        episode_id="ep-b0-1",
        run_id="run-b0",
    )
    ep = result.episode

    # Turn 1 failed regression (no early stop), Turn 2 switched to [S, R] parallel -> early stop!
    assert ep.ended_by == ErrorCode.EARLY_STOPPED
    assert len(ep.turns) == 2
    assert ep.turns[0].roles == (Role.SEARCHER, Role.CODER, Role.TESTER)
    assert ep.turns[0].tester_status == TesterStatus.REGRESSION_FAILED
    assert not ep.turns[0].early_stopped
    assert set(ep.turns[1].roles) == {Role.SEARCHER, Role.REVIEWER, Role.CODER, Role.TESTER}
    assert ep.turns[1].tester_status == TesterStatus.REPRO_VERIFIED_PASS
    assert ep.turns[1].early_stopped
    assert len(sub.seen_prompts["tester"]) == 1  # Second turn reruns the same public check.

    # Verify verified patch artifact matches fixed calc.py
    assert ep.patch is not None and ep.patch.apply_verified and not ep.patch.is_empty
    assert ep.patch.changed_files == ("calc.py",)

    # Verify Turn 2 inputs: reviewer received prev.coder + previous_view; searcher received Mem_S
    rev_state = yaml.safe_load(sub.seen_prompts["reviewer"][0].split("\n## Steps\n")[0])
    assert rev_state["cross_turn_refs"]["prev.coder"]["status"] == "ok"
    assert rev_state["previous_view"]["tester_status"] == TesterStatus.REGRESSION_FAILED.value
    searcher_t2 = yaml.safe_load(sub.seen_prompts["searcher"][2].split("\n## Steps\n")[0])
    assert any("Found calc.py" in entry for entry in searcher_t2["self_memory"])

    # Verify zero secret leakage into any prompt
    all_prompt_text = "\n".join(p for prompts in sub.seen_prompts.values() for p in prompts)
    for secret in ("SECRET_REF_PATCH_MARKER", "SECRET_F2P_TEST_NAME", "SECRET_P2P_TEST_NAME"):
        assert secret not in all_prompt_text


def test_dynamic_main_invalid_yaml_preserves_prior_workspace_edits_and_skips_workers(
    tmp_path: Path,
) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run",
        origin,
        task.base_commit,
        use_docker=False,
        command_runner=run_local_command,
    )

    t1_dag = """diagnosis: Turn 1 locate and edit.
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
```"""
    t2_bad_yaml = "diagnosis: oops forgot yaml block"
    t3_dag = """diagnosis: Turn 3 retest after keeping Turn 1 edit.
```yaml
steps:
  - step: 1
    agents:
      - agent: coder
        ref: []
  - step: 2
    agents:
      - agent: tester
        ref: [coder]
```"""

    main = RoleScriptedModel({"main": [t1_dag, t2_bad_yaml, t3_dag]}, name="qwen3-1.7b")
    sub = RoleScriptedModel(
        {
            "searcher": [{"tool": "finish", "report": "calc.py has add bug"}],
            "coder": [
                # Turn 1 writes the actual fix
                {
                    "tool": "Edit",
                    "path": "calc.py",
                    "old_string": "return a - b",
                    "new_string": "return a + b",
                },
                {"tool": "finish", "report": "Fixed add()"},
                # Turn 3 makes no further change (relies on Turn 1 edit still being on disk!)
                {"tool": "finish", "report": "Verified Turn 1 fix still present"},
            ],
            "tester": [
                # Turn 1 writes weak repro -> does not fail on base -> no early stop
                {"tool": "finish", "repro_script": "assert True\n", "report": "weak"},
                # Turn 3 writes real repro -> passes because Turn 1 edit was NOT rolled back!
                {
                    "tool": "finish",
                    "repro_script": "from calc import add\nassert add(1, 2) == 3\n",
                    "report": "real repro passed",
                },
            ],
        }
    )

    config = RunConfig(experiment_group=ExperimentGroup.B3, policy_version="b3-sft")
    result = run_episode(
        task,
        config,
        ws,
        sub_model=sub,
        main_model=main,
        episode_id="ep-b3-1",
        run_id="run-b3",
    )
    ep = result.episode

    assert len(ep.turns) == 3
    assert (
        ep.turns[0].dag_valid
        and ep.turns[0].tester_status == TesterStatus.REPRO_DID_NOT_FAIL_ON_BASE
    )
    assert not ep.turns[1].dag_valid
    assert ep.turns[1].error_type == TopologyErrorType.YAML_PARSE_ERROR
    assert ep.turns[1].tester_status == TesterStatus.NOT_RUN
    assert ep.turns[2].dag_valid and ep.turns[2].tester_status == TesterStatus.REPRO_VERIFIED_PASS
    assert ep.ended_by == ErrorCode.EARLY_STOPPED
    assert (
        ep.patch is not None and ep.patch.apply_verified and ep.patch.changed_files == ("calc.py",)
    )

    # Turn 3 Main saw the Turn 2 YAML validation failure in history_views
    t3_main_state = json.loads(main.seen_prompts["main"][2])
    assert (
        t3_main_state["history_views"][1]["error_type"] == TopologyErrorType.YAML_PARSE_ERROR.value
    )


def test_b1_full_serial_and_memory_not_invoked_vs_empty_report(tmp_path: Path) -> None:
    memory = EpisodeMemory()
    assert memory.resolve_prev_ref(Role.PLANNER) == {"status": "not_invoked", "report": ""}
    memory.record_turn(
        turn=1,
        diagnosis="t1",
        dag_valid=True,
        error_type=TopologyErrorType.NONE,
        error_detail=None,
        node_reports={Role.PLANNER: ""},
        tester_status=TesterStatus.REPRO_FAILED_ON_CANDIDATE,
        tester_summary="fail",
        diff_stat="(no changes)",
    )
    assert memory.resolve_prev_ref(Role.PLANNER) == {"status": "empty_report", "report": ""}
    assert memory.resolve_prev_ref(Role.REVIEWER) == {"status": "not_invoked", "report": ""}

    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run-b1",
        origin,
        task.base_commit,
        use_docker=False,
        command_runner=run_local_command,
    )
    order: list[str] = []

    class TrackingSub:
        name = "track-8b"

        def count_tokens(self, system: str, user: str) -> int:
            return 10

        def reply(self, system: str, user: str, max_tokens: int) -> Reply:
            role = yaml.safe_load(user.split("\n## Steps\n", 1)[0])["role"]
            order.append(role)
            if role == "coder":
                ws.edit_file("calc.py", "return a - b", "return a + b")
            if role == "tester":
                return Reply(
                    json.dumps(
                        {
                            "tool": "finish",
                            "repro_script": "from calc import add\nassert add(1, 1) == 2\n",
                            "report": "ok",
                        }
                    ),
                    self.name,
                    10,
                    5,
                )
            return Reply(json.dumps({"tool": "finish", "report": f"{role} done"}), self.name, 10, 5)

        def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
            return [self.reply(s, u, max_tokens) for s, u in prompts]

    res = run_episode(
        task,
        RunConfig(experiment_group=ExperimentGroup.B1, policy_version="b1-serial"),
        ws,
        sub_model=TrackingSub(),
        episode_id="ep-b1",
        run_id="run-b1",
    )
    assert res.episode.ended_by == ErrorCode.EARLY_STOPPED
    assert order == ["searcher", "planner", "reviewer", "coder", "tester"]


def test_unified_token_budget_seals_candidate_and_tracks_prompt_plus_completion(
    tmp_path: Path,
) -> None:
    origin, task = _make_repo_and_task(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run-budget",
        origin,
        task.base_commit,
        use_docker=False,
        command_runner=run_local_command,
    )
    sub = RoleScriptedModel(
        {
            "searcher": [{"tool": "finish", "report": "found"}],
            "coder": [{"tool": "finish", "report": "noop"}],
            "tester": [{"tool": "finish", "repro_script": "", "report": "noop"}],
        }
    )
    res = run_episode(
        task,
        RunConfig(experiment_group=ExperimentGroup.B0, policy_version="b0"),
        ws,
        sub_model=sub,
        episode_id="ep-budget",
        run_id="run-budget",
        # Each scripted reply uses 10 input + 5 output = 15 tokens; cap at 20 triggers mid-turn stop
        harness=HarnessSettings(task_token_budget=20),
    )
    assert res.episode.ended_by == ErrorCode.BUDGET_EXHAUSTED
    assert res.episode.turns[0].tester_status == TesterStatus.NOT_RUN
    partial = res.episode.turns[0]
    assert partial.completed_roles is not None and len(partial.completed_roles) < partial.num_nodes
    assert Role.TESTER not in partial.completed_roles
    assert res.episode.patch is not None and res.episode.patch.apply_verified
    assert len(res.episode.turns) == 1
    assert res.episode.prompt_tokens + res.episode.completion_tokens > 0


def test_vllm_deepseek_and_compatible_api_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-fixture")
    monkeypatch.setenv("COPATCH_API_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("COPATCH_API_KEY", "api-key")
    monkeypatch.setenv("COPATCH_API_MODEL", "api-fixture")

    http_conn = MagicMock()
    https_conn = MagicMock()
    monkeypatch.setattr("http.client.HTTPConnection", http_conn)
    monkeypatch.setattr("http.client.HTTPSConnection", https_conn)

    body = json.dumps(
        {
            "model": "reported-model",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }
    ).encode()
    for conn in (http_conn, https_conn):
        resp = conn.return_value.getresponse.return_value
        resp.status = 200
        resp.read.return_value = body

    vllm = VLLMClient("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B-AWQ")
    assert vllm.reply("sys", "usr", 32) == Reply("ok", "reported-model", 12, 4)
    vllm_payload = json.loads(http_conn.return_value.request.call_args.kwargs["body"])
    assert vllm_payload["temperature"] == 0
    assert vllm_payload["chat_template_kwargs"] == {"enable_thinking": False}

    # Reserve the exact chat-formatted worker input, including the generation prompt.
    http_conn.return_value.getresponse.return_value.read.return_value = b'{"count":545}'
    assert vllm.count_tokens("sys", "usr") == 545
    req = http_conn.return_value.request.call_args
    assert req.args == ("POST", "/tokenize")
    assert json.loads(req.kwargs["body"]) == {
        "model": vllm_payload["model"],
        "messages": vllm_payload["messages"],
        "chat_template_kwargs": vllm_payload["chat_template_kwargs"],
        "add_generation_prompt": True,
    }
    http_conn.return_value.getresponse.return_value.read.return_value = b"{}"
    with pytest.raises(RuntimeError, match="invalid prompt token count"):
        vllm.count_tokens("sys", "usr")

    # Remote non-loopback HTTP must be rejected
    with pytest.raises(ValueError, match="HTTPS"):
        VLLMClient("http://remote-host.example/v1", "Qwen/Qwen3-8B-AWQ")

    ds = DeepSeek()
    cached = json.loads(body)
    cached["usage"]["prompt_cache_hit_tokens"] = 8
    https_conn.return_value.getresponse.return_value.read.return_value = json.dumps(cached).encode()
    assert ds.reply("sys", "usr", 32) == Reply("ok", "reported-model", 12, 4, 8)
    https_conn.return_value.getresponse.return_value.read.return_value = body
    ds_payload = json.loads(https_conn.return_value.request.call_args.kwargs["body"])
    assert ds_payload["thinking"] == {"type": "disabled"}
    assert "response_format" not in ds_payload
    worker = DeepSeek(json_output=True)
    assert worker._payload("sys", "usr", 32)["response_format"] == {"type": "json_object"}

    api = CompatibleAPI.from_env()
    assert api.reply("sys", "usr", 32) == Reply("ok", "reported-model", 12, 4)


def test_journal_rebuild_cli_help_zero_deps_and_summarize_filter_commands(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.add("start", instance_id="demo__1")
    journal.add("model", role="main", input_tokens=10, output_tokens=4)
    original = journal.path.read_bytes()
    journal.rebuild_index()
    journal.index.unlink()
    journal.rebuild_index()
    with sqlite3.connect(journal.index) as db:
        rows = db.execute("SELECT line, kind FROM events ORDER BY line").fetchall()
    assert rows == [(1, "start"), (2, "model")]
    assert journal.path.read_bytes() == original

    # --help must work without torch/transformers and without creating files
    empty_cwd = tmp_path / "empty"
    empty_cwd.mkdir()
    bootstrap = """
import runpy, sys
sys.modules["torch"] = sys.modules["transformers"] = None
import copatch_rl.agent, copatch_rl.cli, copatch_rl.__main__
sys.argv = ["copatch", "--help"]
runpy.run_module("copatch_rl", run_name="__main__")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", bootstrap], cwd=empty_cwd, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "filter-sft" in proc.stdout and "summarize" in proc.stdout
    assert list(empty_cwd.iterdir()) == []

    # Test CLI filter-sft and summarize end-to-end
    valid_yaml = (
        "diagnosis: simple fix\n```yaml\nsteps:\n"
        "  - step: 1\n    agents:\n      - agent: searcher\n        ref: []\n"
        "  - step: 2\n    agents:\n      - agent: coder\n        ref: [searcher]\n"
        "  - step: 3\n    agents:\n      - agent: tester\n        ref: [coder]\n```"
    )
    sft_in = tmp_path / "raw_sft.jsonl"
    sft_out = tmp_path / "clean_sft.jsonl"
    audit_out = tmp_path / "audit.jsonl"
    sample = SFTSample(
        source="synthetic",
        instance_id="demo__1",
        episode_id="syn-1",
        turn=1,
        visible_context="issue",
        target_output=valid_yaml,
        difficulty=Difficulty.EASY,
        score_status="not_executed",
        grade=None,
    )
    sft_in.write_text(sample.model_dump_json() + "\n", encoding="utf-8")
    assert (
        cli.main(
            [
                "filter-sft",
                "--input",
                str(sft_in),
                "--output",
                str(sft_out),
                "--audit-output",
                str(audit_out),
            ]
        )
        == 0
    )
    assert len(sft_out.read_text(encoding="utf-8").splitlines()) == 1
    assert len(audit_out.read_text(encoding="utf-8").splitlines()) == 1

    # Summarize a scored episode
    origin, task = _make_repo_and_task(tmp_path / "sum_repo")
    ws = RepoWorkspace(
        tmp_path / "sum_run",
        origin,
        task.base_commit,
        use_docker=False,
        command_runner=run_local_command,
    )
    sub = RoleScriptedModel(
        {
            "searcher": [{"tool": "finish", "report": "ok"}],
            "coder": [
                {
                    "tool": "Edit",
                    "path": "calc.py",
                    "old_string": "return a - b",
                    "new_string": "return a + b",
                },
                {"tool": "finish", "report": "ok"},
            ],
            "tester": [
                {
                    "tool": "finish",
                    "repro_script": "from calc import add\nassert add(1, 2) == 3\n",
                    "report": "ok",
                }
            ],
        }
    )
    run_res = run_episode(
        task,
        RunConfig(experiment_group=ExperimentGroup.B0, policy_version="b0"),
        ws,
        sub_model=sub,
        episode_id="ep-sum",
        run_id="run-sum",
    )
    scored = reward_episode(
        run_res.episode,
        task.difficulty,
        lambda patch: GraderResult(
            instance_id=patch.instance_id,
            base_commit=patch.base_commit,
            patch_sha256=patch.patch_sha256,
            status="GRADED",
            f2p_passed=1,
            f2p_total=1,
            p2p_passed=1,
            p2p_total=1,
            resolved=True,
        ),
    )
    summary = cli.summarize_episodes([scored])
    assert summary["resolved_rate"] == 1.0
    assert summary["yaml_parseable_turn_rate"] == 1.0
    assert summary["dag_executable_turn_rate"] == 1.0
    assert summary["node_cap_compliant_turn_rate"] == 1.0
    assert summary["public_pass_official_fail_count"] == 0
