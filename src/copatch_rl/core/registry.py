"""Action permissions are enforced before a backend is called."""

from pathlib import PurePosixPath

from copatch_rl.contracts import Action, Role, ToolName

SUB_TOOLS = {
    ToolName.CALL_PLANNER: Role.PLANNER,
    ToolName.CALL_CODER: Role.CODER,
    ToolName.CALL_REVIEWER: Role.REVIEWER,
}
MAIN_TOOLS = tuple(ToolName)
SINGLE_TOOLS = (
    ToolName.READ_FILE,
    ToolName.APPLY_PATCH,
    ToolName.RUN_PUBLIC_TESTS,
    ToolName.SUBMIT,
)


def checked_path(path: str, allowed: tuple[str, ...]) -> str:
    value = PurePosixPath(path)
    if (
        not path
        or "\\" in path
        or "\x00" in path
        or value.is_absolute()
        or ".." in value.parts
        or str(value) != path
        or path not in allowed
    ):
        raise PermissionError("path is outside the task file allowlist")
    return path


def validate_scope(
    action: Action, allowed: tuple[str, ...], suite: str, readable: tuple[str, ...] | None = None
) -> None:
    args = action.arguments
    if action.tool_name in (ToolName.READ_FILE, ToolName.APPLY_PATCH):
        checked_path(
            str(args["path"]),
            (readable or allowed) if action.tool_name == ToolName.READ_FILE else allowed,
        )
    if action.tool_name == ToolName.CALL_CODER:
        for path in args["files"]:
            checked_path(str(path), allowed)
    if action.tool_name == ToolName.RUN_PUBLIC_TESTS and args["test_suite_id"] != suite:
        raise PermissionError("suite is outside the task public suite")
