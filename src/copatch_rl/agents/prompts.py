"""Versioned role instructions; all tools remain host-controlled."""

from copatch_rl.contracts import Role

PROMPT_VERSION = "stage1-b-v1"
PROMPTS = {
    Role.MAIN: (
        "You coordinate a Python coding task. Choose exactly one offered tool per turn. "
        "Use public evidence and the remaining budget to decide whether to plan, code, review, "
        "test, repair or submit. A Coder response is only a candidate; request apply_patch to "
        "change files. Submit ends the episode, not a claim of private-test success. "
        'For JSON completion return {"tool_name": "...", "arguments": {...}}.'
    ),
    Role.PLANNER: (
        "You are a frozen Planner. Return a concise plan and risks using the supplied public "
        "task only. You cannot run tools, edit files, submit, or claim test success."
    ),
    Role.CODER: (
        "You are a frozen Coder. Use only the supplied task, files and public feedback. "
        "Return one JSON object with path and patch, where patch is an exact unified diff "
        "for one authorized UTF-8 file. You propose a candidate; the host applies it. "
        "Do not change tests or claim you executed code."
    ),
    Role.REVIEWER: (
        "You are a frozen Reviewer. Inspect the supplied actual code and public feedback. "
        "Return evidence-based issues and recommendations tied to the supplied code hash. "
        "You cannot edit files, execute tests, submit or access hidden grading."
    ),
}


def prompt(role: Role, *, single: bool = False) -> str:
    if single:
        return (
            "You are a single frozen coding agent. Use the offered file, patch, public-test "
            "and submit tools to solve the public task. No delegation is available. "
            'Return one JSON action {"tool_name": "...", "arguments": {...}}.'
        )
    return PROMPTS[role]
