import subprocess
import sys
from pathlib import Path

import pytest

from copatch_rl import tools
from copatch_rl.contracts import Role, TesterStatus
from copatch_rl.execution.project import (
    RepoWorkspace,
    SandboxError,
    export_and_verify_patch,
    run_local_command,
    run_tester_verification,
    sanitize_git_history,
    verify_clean_git_history,
)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _create_mini_repo(root: Path) -> tuple[Path, str, str]:
    """Create a real local Git repo with a buggy base_commit and a future fix commit."""
    repo = root / "origin_repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@copatch.local")
    _git(repo, "config", "user.name", "CoPatch Test")

    (repo / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b  # bug\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    (repo / "legacy.py").write_text("LEGACY = True\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_mul_regression():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base buggy commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Add a future fix commit, branch, and tag that MUST be purged before agent execution!
    (repo / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-am", "secret future PR fix")
    future_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", "pr-solution")
    _git(repo, "tag", "v-fixed")
    return repo, base_sha, future_sha


def test_role_tool_permission_matrix_and_zero_tool_main(tmp_path: Path) -> None:
    origin, base_sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run", origin, base_sha, use_docker=False, command_runner=run_local_command
    )

    # Main has zero tools
    for tool_name in ("Read", "Write", "Edit", "Glob", "Grep", "Bash"):
        with pytest.raises(PermissionError):
            tools.check_tool_permission(Role.MAIN, tool_name)

    # Readonly roles cannot Write or Edit
    for role in (Role.SEARCHER, Role.PLANNER, Role.REVIEWER, Role.TESTER):
        for write_tool in ("Write", "Edit"):
            with pytest.raises(PermissionError):
                tools.execute_tool(
                    role,
                    ws,
                    {"tool": write_tool, "path": "calc.py", "content": "hacked"},
                )

    # Planner cannot Grep or Bash
    with pytest.raises(PermissionError):
        tools.execute_tool(Role.PLANNER, ws, {"tool": "Grep", "pattern": "def "})
    with pytest.raises(PermissionError):
        tools.execute_tool(Role.PLANNER, ws, {"tool": "Bash", "command": "echo hi"})

    # Coder can read, edit, write, glob, grep, bash; path escapes are rejected
    assert "calc.py" in tools.execute_tool(Role.SEARCHER, ws, {"tool": "Glob", "pattern": "*.py"})
    assert "calc.py:1:def add" in tools.execute_tool(
        Role.SEARCHER, ws, {"tool": "Grep", "pattern": "^def add"}
    )
    assert "1: def add" in tools.execute_tool(
        Role.PLANNER, ws, {"tool": "Read", "path": "calc.py", "offset": 1, "limit": 2}
    )
    with pytest.raises(ValueError):
        tools.execute_tool(
            Role.CODER, ws, {"tool": "Write", "path": "../escape.py", "content": "x"}
        )
    with pytest.raises(ValueError):
        tools.execute_tool(Role.CODER, ws, {"tool": "Write", "path": ".git/HEAD", "content": "x"})


def test_write_limits_only_whole_file_overwrites(tmp_path: Path) -> None:
    origin, sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(tmp_path / "run", origin, sha)

    def write(content: str) -> None:
        tools.execute_tool(
            Role.CODER, ws, {"tool": "Write", "path": "notes.txt", "content": content}
        )

    target = ws.repo / "notes.txt"
    write("line\n" * 100)
    write("x" * 8192)
    write("first\n" + "line\n" * 100)
    before = target.read_bytes()
    with pytest.raises(ValueError, match="Read.*Edit"):
        write("partial replacement")
    assert target.read_bytes() == before
    tools.execute_tool(
        Role.CODER,
        ws,
        {"tool": "Edit", "path": "notes.txt", "old_string": "first", "new_string": "updated"},
    )
    assert target.read_text() == "updated\n" + "line\n" * 100

    target.unlink()
    write("文" * 3000)  # New files are allowed. An existing long line is measured in bytes.
    with pytest.raises(ValueError, match="8192 bytes"):
        write("partial replacement")
    assert target.read_text() == "文" * 3000


def test_edit_hints_preserve_exact_matching(tmp_path: Path) -> None:
    origin, sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(tmp_path / "run", origin, sha)
    target = ws.repo / "calc.py"
    before = target.read_bytes()

    def edit(old: str) -> None:
        tools.execute_tool(
            Role.CODER,
            ws,
            {"tool": "Edit", "path": "calc.py", "old_string": old, "new_string": "fixed"},
        )

    with pytest.raises(ValueError, match="no exact match") as error:
        edit("2:     return a - b  # bug")
    assert "Source from line 1:\n```\ndef add" in str(error.value)
    assert "\n    return a - b  # bug\n\ndef mul" in str(error.value)
    with pytest.raises(ValueError, match="Grep.*Read"):
        edit("unknown_function")
    with pytest.raises(ValueError, match="lines 2 and 5.*unique") as error:
        edit("return")
    assert "\n    return a - b  # bug\n" in str(error.value)
    assert target.read_bytes() == before
    edit("return a - b  # bug")
    assert target.read_bytes() == before.replace(b"return a - b  # bug", b"fixed")


def test_edit_near_match_shows_eight_raw_lines_without_writing(tmp_path: Path) -> None:
    origin, sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(tmp_path / "run", origin, sha)
    lines = [f'    label = "item {i}"' for i in range(16)]
    lines[8] = '\treturn "quoted value"'
    source = "\n".join(lines)
    ws.write_file("sample.py", source)
    with pytest.raises(ValueError, match="no exact match") as error:
        ws.edit_file("sample.py", 'return "quoted values"', "wrong")
    assert str(error.value).split("```")[1] == "\n" + "\n".join(lines[5:13]) + "\n"
    assert (ws.repo / "sample.py").read_text() == source


def test_sanitize_git_history_purges_future_commits_branches_tags_and_reflogs(
    tmp_path: Path,
) -> None:
    origin, base_sha, future_sha = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run",
        origin,
        base_sha,
        sanitize=True,
        use_docker=False,
        command_runner=run_local_command,
    )

    verify_clean_git_history(ws.repo, base_sha, forbidden_commits=(future_sha,))
    assert _git(ws.repo, "rev-parse", "HEAD") == base_sha
    assert _git(ws.repo, "branch", "-a") == f"* (HEAD detached at {base_sha[:7]})" or (
        "pr-solution" not in _git(ws.repo, "branch", "-a")
    )
    assert _git(ws.repo, "tag", "-l") == ""
    assert future_sha not in _git(ws.repo, "log", "--all", "--format=%H")

    # Calling sanitize_git_history on a non-git dir fails explicitly
    non_git = tmp_path / "not-git"
    non_git.mkdir()
    with pytest.raises(SandboxError):
        sanitize_git_history(non_git, base_sha)


def test_patch_export_includes_new_modified_deleted_files_and_verifies_real_apply(
    tmp_path: Path,
) -> None:
    origin, base_sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run", origin, base_sha, use_docker=False, command_runner=run_local_command
    )

    # 1. Clean unchanged workspace -> verified empty patch
    empty_art = export_and_verify_patch(ws, "mini__1")
    assert empty_art.is_empty and empty_art.apply_verified

    # 2. Modify existing file, add untracked helper + empty __init__.py, delete legacy.py,
    #    and drop a transient __pycache__ artifact that must be excluded.
    ws.edit_file("calc.py", "return a - b  # bug", "return a + b")
    ws.write_file("helpers/extra.py", "def ok() -> bool:\n    return True\n")
    ws.write_file("helpers/__init__.py", "")
    (ws.repo / "legacy.py").unlink()
    cache_dir = ws.repo / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "calc.cpython-311.pyc").write_bytes(b"\x00\x01\x02")

    art = export_and_verify_patch(ws, "mini__1")
    assert not art.is_empty
    assert art.apply_verified, art.verification_error
    assert art.added_files == ("helpers/__init__.py", "helpers/extra.py")
    assert art.changed_files == ("calc.py",)
    assert art.deleted_files == ("legacy.py",)
    assert "__pycache__/calc.cpython-311.pyc" not in art.file_sha256
    assert "helpers/extra.py" in art.patch_text

    # 3. Changed workspace yet forced empty patch -> DELIVERY_FAULT (apply_verified=False)
    empty_fault = export_and_verify_patch(ws, "mini__1", force_patch_text="")
    assert not empty_fault.apply_verified
    assert empty_fault.verification_error is not None

    # 4. Patch that omits the newly added file -> real apply + SHA-256 catches mismatch!
    partial_diff = subprocess.run(
        ["git", "diff", base_sha, "--", "calc.py"],
        cwd=ws.repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    mismatch_fault = export_and_verify_patch(ws, "mini__1", force_patch_text=partial_diff)
    assert not mismatch_fault.apply_verified
    assert "hashes differ" in (mismatch_fault.verification_error or "")

    # 5. Corrupted patch fails git apply -> DELIVERY_FAULT
    corrupt_fault = export_and_verify_patch(ws, "mini__1", force_patch_text="not a valid diff\n")
    assert not corrupt_fault.apply_verified
    assert "git apply failed" in (corrupt_fault.verification_error or "")


def test_tester_three_step_anti_false_green_state_machine(tmp_path: Path) -> None:
    origin, base_sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run", origin, base_sha, use_docker=False, command_runner=run_local_command
    )

    # 1. Weak repro script that passes on unpatched base_commit -> REPRO_DID_NOT_FAIL_ON_BASE
    weak_repro = "from calc import mul\nassert mul(2, 3) == 6\n"
    r_weak = run_tester_verification(ws, repro_script=weak_repro)
    assert r_weak.status == TesterStatus.REPRO_DID_NOT_FAIL_ON_BASE

    # 2. Valid repro script (fails on base) on still-buggy candidate -> REPRO_FAILED_ON_CANDIDATE
    real_repro = "from calc import add\nassert add(2, 3) == 5\n"
    r_still_broken = run_tester_verification(ws, repro_script=real_repro)
    assert r_still_broken.status == TesterStatus.REPRO_FAILED_ON_CANDIDATE

    # 3. Fix add() BUT break mul() -> repro passes, regression fails -> REGRESSION_FAILED!
    ws.edit_file("calc.py", "return a - b  # bug", "return a + b")
    ws.edit_file("calc.py", "return a * b", "return a + b")
    r_reg_fail = run_tester_verification(ws, repro_script=real_repro)
    assert r_reg_fail.status == TesterStatus.REGRESSION_FAILED

    # 4. Fix both properly, but run pytest with zero matching tests -> NO_TESTS_COLLECTED
    ws.edit_file(
        "calc.py",
        "def mul(a: int, b: int) -> int:\n    return a + b",
        "def mul(a: int, b: int) -> int:\n    return a * b",
    )
    r_no_tests = run_tester_verification(
        ws,
        repro_script=real_repro,
        regression_cmd=[sys.executable, "-m", "pytest", "-k", "nonexistent"],
    )
    assert r_no_tests.status == TesterStatus.NO_TESTS_COLLECTED

    # 5. Valid repro fails on base, passes on candidate, regression passes -> REPRO_VERIFIED_PASS!
    r_pass = run_tester_verification(ws, repro_script=real_repro)
    assert r_pass.status == TesterStatus.REPRO_VERIFIED_PASS

    # 6. A tester repro attempting to write inside cwd cannot mutate workspace.repo
    mutating_repro = (
        "from pathlib import Path\n"
        "Path('sneaky.txt').write_text('mutated')\n"
        "from calc import add\nassert add(2, 3) == 5\n"
    )
    r_ro = run_tester_verification(ws, repro_script=mutating_repro)
    assert r_ro.status == TesterStatus.REPRO_VERIFIED_PASS
    assert not (ws.repo / "sneaky.txt").exists()


def test_tester_requires_a_passing_baseline_test(tmp_path: Path) -> None:
    repo, sha, _ = _create_mini_repo(tmp_path)
    ws = RepoWorkspace(
        tmp_path / "run", repo, sha, use_docker=False, command_runner=run_local_command
    )
    ws.edit_file("calc.py", "return a - b  # bug", "return a + b")
    repro = "from calc import add\nassert add(2, 3) == 5"
    extra_test = "def test_new():\n    assert True\n"
    ws.write_file("test_new.py", extra_test)
    ws.write_file("test_calc.py", extra_test)

    for targets in (["test_new.py"], ["test_calc.py::test_new"], None):
        result = run_tester_verification(ws, repro_script=repro, regression_targets=targets)
        assert result.status == TesterStatus.NO_TESTS_COLLECTED

    # Adding another test to an existing module does not invalidate the original test.
    original = (ws.base_repo / "test_calc.py").read_text()
    ws.write_file("test_calc.py", original + "\n" + extra_test)
    assert (
        run_tester_verification(ws, repro_script=repro).status == TesterStatus.REPRO_VERIFIED_PASS
    )
