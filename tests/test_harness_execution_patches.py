import difflib

import pytest

from copatch_rl.harness.patches import PatchError, apply_unified_patch


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("one\ntwo\nthree\n", "one\nchanged\nthree\n"),
        ("1\n2\n3\n4\n5\n6\n7\n8\n", "1\nnew\n3\n4\n5\n6\n7\nlast\n"),
        ("", "created\n"),
        ("deleted\n", ""),
        ("α\r\nβ\r\n", "α\r\nγ\r\n"),
    ],
)
def test_exact_patch_matches_text_and_bytes(before, after):
    patch = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/mod.py",
            tofile="b/mod.py",
            n=0,
        )
    )
    assert apply_unified_patch("mod.py", before.encode(), patch) == after.encode()


def test_create_delete_and_missing_newline():
    create = "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+value\n\\ No newline at end of file\n"
    assert apply_unified_patch("new.py", None, create) == b"value"
    delete = "--- a/new.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-value\n\\ No newline at end of file\n"
    assert apply_unified_patch("new.py", b"value", delete) is None


def test_git_preamble_is_checked():
    patch = (
        "diff --git a/a.py b/a.py\nindex abc123..def123 100644\n"
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
    )
    assert apply_unified_patch("a.py", b"old\n", patch) == b"new\n"


@pytest.mark.parametrize(
    "path", ["../x", "/x", "a/../x", ".git/config", "a\\x", "C:x", "a//x", "CON", "x\x00"]
)
def test_unsafe_target_rejected(path):
    with pytest.raises(PatchError):
        apply_unified_patch(path, b"old\n", "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n")


@pytest.mark.parametrize(
    "patch",
    [
        "--- a/other.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-wrong\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -2 +1 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +2 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1,2 +1 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -0 +1 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n+extra\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n old\n",
        "--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+new\n",
        "--- a/a.py\n+++ /dev/null\n@@ -0,0 +1 @@\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n--- a/b.py\n+++ b/b.py\n",
        "*** Begin Patch\n*** Update File: a.py\n-old\n+new\n*** End Patch\n",
        "diff --git a/a.py b/b.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n",
    ],
)
def test_malformed_stale_or_multifile_diff_rejected(patch):
    with pytest.raises(PatchError):
        apply_unified_patch("a.py", b"old\n", patch)


def test_no_fuzzy_hunks_or_partial_deletion():
    with pytest.raises(PatchError):
        apply_unified_patch(
            "a.py", b"prefix\nold\n", "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
        )
    with pytest.raises(PatchError):
        apply_unified_patch(
            "a.py", b"old\nremaining\n", "--- a/a.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
        )
