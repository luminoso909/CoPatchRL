"""Application identifiers leave room for runtime session suffixes."""

import re


def validate_run_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ValueError("run ID requires 1-96 letters, digits, underscores or hyphens")
    return value
