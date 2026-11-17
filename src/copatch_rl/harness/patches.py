"""Exact, single-file unified diffs; no shell, fuzzy matching, or path expansion."""

from __future__ import annotations

import re
from pathlib import PureWindowsPath


class PatchError(ValueError):
    """A patch is malformed, out of scope, or does not match its preimage."""


def validate_path(path: str) -> str:
    if not isinstance(path, str) or not path or "\\" in path:
        raise PatchError("Expected a relative POSIX path")
    for part in path.split("/"):
        if (
            part in {"", ".", ".."}
            or part.casefold() == ".git"
            or part.endswith((".", " "))
            or any(ord(c) < 32 or c in ':<>"|?*' for c in part)
            or PureWindowsPath(part).is_reserved()
        ):
            raise PatchError("Unsafe path")
    return path


def _lines(value: bytes) -> list[bytes]:
    parts = value.split(b"\n")
    return [part + b"\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _header(value: bytes, prefix: bytes, path: str) -> bool:
    if not value.startswith(prefix):
        raise PatchError("Missing unified diff file headers")
    name = value[len(prefix) :].rstrip(b"\r\n").split(b"\t", 1)[0].decode("utf-8")
    if name == "/dev/null":
        return False
    if name != path and name.startswith(("a/", "b/")):
        name = name[2:]
    if validate_path(name) != path:
        raise PatchError("Patch targets another file")
    return True


def apply_unified_patch(path: str, before: bytes | None, patch: str) -> bytes | None:
    """Apply one exact text diff, including create/delete and final-newline markers.

    The caller must authorize the path and compare the whole-workspace base hash.
    Headers and every hunk position, count, and old byte are checked. Renames, binary
    diffs, modes, multiple-file patches and fuzzy/context-free formats are rejected.
    """
    validate_path(path)
    if not isinstance(patch, str) or not patch:
        raise PatchError("Empty patch")
    try:
        encoded = patch.encode("utf-8")
        if before is not None:
            before.decode("utf-8")
    except (UnicodeError, AttributeError) as exc:
        raise PatchError("Only UTF-8 text patches are supported") from exc
    lines = _lines(encoded)
    cursor = 0
    if lines[0].startswith(b"diff --git "):
        expected = f"diff --git a/{path} b/{path}".encode()
        if lines[0].rstrip(b"\r\n") != expected:
            raise PatchError("Git diff targets another file")
        cursor += 1
        if cursor < len(lines) and lines[cursor].startswith(b"index "):
            if not re.fullmatch(
                rb"index [0-9a-f]+\.\.[0-9a-f]+(?: [0-7]{6})?\r?\n?", lines[cursor]
            ):
                raise PatchError("Invalid Git index header")
            cursor += 1
    if len(lines) < cursor + 3:
        raise PatchError("Incomplete unified diff")
    old_exists = _header(lines[cursor], b"--- ", path)
    new_exists = _header(lines[cursor + 1], b"+++ ", path)
    if old_exists != (before is not None) or not (old_exists or new_exists):
        raise PatchError("File existence does not match patch")
    source = _lines(before or b"")
    output: list[bytes] = []
    position = 0
    cursor += 2
    hunk_count = 0
    while cursor < len(lines):
        match = re.fullmatch(
            rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\r\n]*\r?\n?", lines[cursor]
        )
        if match is None:
            raise PatchError("Expected a unified diff hunk")
        old_start, old_count, new_start, new_count = (
            int(match[1]),
            int(match[2] or b"1"),
            int(match[3]),
            int(match[4] or b"1"),
        )
        if (old_count and not old_start) or (new_count and not new_start):
            raise PatchError("Invalid hunk position")
        old_target = old_start - bool(old_count)
        new_target = new_start - bool(new_count)
        if old_target < position or old_target > len(source):
            raise PatchError("Overlapping or out-of-range hunk")
        output.extend(source[position:old_target])
        position = old_target
        if len(output) != new_target:
            raise PatchError("Inconsistent new hunk position")
        cursor += 1
        old_seen = new_seen = 0
        while cursor < len(lines) and not lines[cursor].startswith(b"@@ "):
            line = lines[cursor]
            if not line or line[:1] not in {b" ", b"-", b"+"}:
                raise PatchError("Invalid hunk line")
            kind, content = line[:1], line[1:]
            cursor += 1
            if (
                cursor < len(lines)
                and lines[cursor].rstrip(b"\r\n") == b"\\ No newline at end of file"
            ):
                if not content.endswith(b"\n"):
                    raise PatchError("Invalid final-newline marker")
                content = content[:-1]
                cursor += 1
            if kind in {b" ", b"-"}:
                if position >= len(source) or source[position] != content:
                    raise PatchError("Patch preimage does not match")
                position += 1
                old_seen += 1
            if kind in {b" ", b"+"}:
                output.append(content)
                new_seen += 1
            if old_seen > old_count or new_seen > new_count:
                raise PatchError("Hunk line count exceeded")
        if (old_seen, new_seen) != (old_count, new_count):
            raise PatchError("Hunk line count mismatch")
        hunk_count += 1
    output.extend(source[position:])
    if any(not line.endswith(b"\n") for line in output[:-1]):
        raise PatchError("A missing newline must occur at end of file")
    after = b"".join(output)
    if not hunk_count or (not new_exists and after) or (new_exists and after == before):
        raise PatchError("Empty edit or incomplete file deletion")
    return after if new_exists else None
