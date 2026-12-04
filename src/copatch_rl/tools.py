"""Six repository tools and strict per-role permission enforcement (Main has zero tools)."""

from __future__ import annotations

from collections.abc import Mapping

from copatch_rl.contracts import Role
from copatch_rl.execution.project import CheckResult, RepoWorkspace

ALL_TOOLS: frozenset[str] = frozenset({"Read", "Write", "Edit", "Glob", "Grep", "Bash"})

ROLE_TOOLS: dict[Role, frozenset[str]] = {
    Role.MAIN: frozenset(),
    Role.SEARCHER: frozenset({"Read", "Glob", "Grep"}),
    Role.PLANNER: frozenset({"Read", "Glob"}),
    Role.CODER: ALL_TOOLS,
    Role.REVIEWER: frozenset({"Read", "Glob", "Grep"}),
    Role.TESTER: frozenset({"Read", "Glob", "Grep", "Bash"}),
}


def allowed_tools(role: Role) -> frozenset[str]:
    return ROLE_TOOLS[role]


def check_tool_permission(role: Role, tool_name: str) -> None:
    if tool_name not in ALL_TOOLS:
        raise ValueError(f"Unknown tool: {tool_name!r}")
    if tool_name not in ROLE_TOOLS[role]:
        raise PermissionError(
            f"Role {role.value!r} is not permitted to use tool {tool_name!r}. "
            f"Allowed: {sorted(ROLE_TOOLS[role])}"
        )


def read_file(workspace: RepoWorkspace, path: str, offset: int = 1, limit: int = 200) -> str:
    return workspace.read_file(path, offset=offset, limit=limit)


def write_file(workspace: RepoWorkspace, path: str, content: str) -> str:
    workspace.write_file(path, content)
    return f"Wrote {path}"


def edit_file(
    workspace: RepoWorkspace,
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    workspace.edit_file(path, old_string, new_string, replace_all=replace_all)
    return f"Edited {path}"


def glob_files(workspace: RepoWorkspace, pattern: str) -> str:
    matches = workspace.glob(pattern)
    text = "\n".join(matches)
    if len(text) > 16_384:
        return text[:16_384] + "\n[output truncated]"
    return text


def grep_files(workspace: RepoWorkspace, pattern: str, glob: str = "**/*") -> str:
    return workspace.grep(pattern, glob_pattern=glob)


def bash(
    workspace: RepoWorkspace,
    command: str,
    *,
    readonly_repo: bool = True,
    timeout: int = 60,
) -> CheckResult:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("Bash requires a nonempty command string.")
    return workspace.run_command(
        ["bash", "-c", command],
        on_base=False,
        readonly_repo=readonly_repo,
        timeout=timeout,
    )


def execute_tool(
    role: Role,
    workspace: RepoWorkspace,
    call: Mapping[str, object],
    *,
    bash_timeout: int = 60,
) -> str:
    """Validate role permissions and execute one of the 6 repository tools."""
    raw_name = call.get("tool")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Tool call requires a nonempty 'tool' string.")
    canonical = {name.lower(): name for name in ALL_TOOLS}.get(raw_name.strip().lower())
    if canonical is None:
        raise ValueError(f"Unknown tool: {raw_name!r}")
    check_tool_permission(role, canonical)

    if canonical == "Read":
        return read_file(
            workspace,
            call.get("path"),  # type: ignore[arg-type]
            offset=call.get("offset", 1),  # type: ignore[arg-type]
            limit=call.get("limit", 200),  # type: ignore[arg-type]
        )
    if canonical == "Write":
        return write_file(
            workspace,
            call.get("path"),  # type: ignore[arg-type]
            call.get("content"),  # type: ignore[arg-type]
        )
    if canonical == "Edit":
        return edit_file(
            workspace,
            call.get("path"),  # type: ignore[arg-type]
            call.get("old_string"),  # type: ignore[arg-type]
            call.get("new_string"),  # type: ignore[arg-type]
            replace_all=call.get("replace_all", False),  # type: ignore[arg-type]
        )
    if canonical == "Glob":
        return glob_files(workspace, call.get("pattern"))  # type: ignore[arg-type]
    if canonical == "Grep":
        return grep_files(
            workspace,
            call.get("pattern"),  # type: ignore[arg-type]
            glob=call.get("glob", "**/*"),  # type: ignore[arg-type]
        )
    # Bash: repository is ALWAYS mounted read-only (coder uses Write/Edit for repo mutations;
    # tester uses /tmp for temporary repro scripts).
    result = bash(
        workspace,
        call.get("command"),  # type: ignore[arg-type]
        readonly_repo=True,
        timeout=bash_timeout,
    )
    return f"Bash exit {result.returncode}.\n{result.output}"
