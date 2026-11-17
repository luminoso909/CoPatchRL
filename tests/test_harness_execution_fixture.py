import copy

import pytest

from copatch_rl.contracts import ErrorCode
from copatch_rl.harness.execution import BackendError, PublicFeedback, source_hash
from copatch_rl.harness.fixtures import FixtureBackend

PATCH = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"


def backend():
    return FixtureBackend(
        {"a.py": "old\n", "tests.py": "read only\n"},
        allowed_files=("a.py", "new.py"),
        public_results=("TEST_FAILED", "SUCCESS"),
    )


def test_synthetic_loop_and_checkpoint_continuation():
    first = backend()
    assert first.synthetic is True
    assert first.run_public_tests("public").status == "TEST_FAILED"
    initial = first.code_hash()
    updated = first.apply_patch("a.py", PATCH, initial)
    assert updated != initial
    state = first.export_state()
    resumed = backend()
    resumed.restore_state(state)
    assert resumed.read_file("a.py") == "new\n"
    feedback = resumed.run_public_tests("public")
    assert feedback.status == "SUCCESS"
    assert feedback.code_hash == updated
    assert feedback.data["synthetic"] is True
    assert resumed.submit("final") == "final"
    final = resumed.export_state()
    third = backend()
    third.restore_state(final)
    assert third.snapshots["final"]["a.py"] == b"new\n"
    with pytest.raises(BackendError) as error:
        third.apply_patch("a.py", PATCH, third.code_hash())
    assert error.value.code == ErrorCode.PERMISSION_DENIED


def test_no_candidate_execution_and_no_unconfigured_success(tmp_path):
    target = tmp_path / "should-not-exist"
    code = f"from pathlib import Path\nPath({str(target)!r}).touch()\n"
    fixture = FixtureBackend({"candidate.py": code})
    assert fixture.run_public_tests("public").status == "INFRA_ERROR"
    assert not target.exists()


def test_unknown_hash_is_preserved():
    fixture = FixtureBackend(
        {"a.py": ""}, public_results=(PublicFeedback("INFRA_ERROR", None, "No hash"),)
    )
    assert fixture.run_public_tests("public").code_hash is None


def test_permission_stale_hash_and_wrong_suite():
    fixture = backend()
    for path in ("../secret", "tests.py"):
        with pytest.raises(BackendError) as error:
            fixture.apply_patch(path, PATCH, fixture.code_hash())
        assert error.value.code == ErrorCode.PERMISSION_DENIED
    with pytest.raises(BackendError) as error:
        fixture.apply_patch("a.py", PATCH, "stale")
    assert error.value.code == ErrorCode.INVALID_ACTION
    assert fixture.read_file("a.py") == "old\n"
    assert fixture.run_public_tests("other").status == "PERMISSION_DENIED"
    assert fixture.run_public_tests("public").status == "TEST_FAILED"


def test_authorized_create_delete_and_atomic_rejection():
    fixture = backend()
    create = "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+new\n"
    fixture.apply_patch("new.py", create, fixture.code_hash())
    assert fixture.read_file("new.py") == "new\n"
    delete = "--- a/new.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-new\n"
    fixture.apply_patch("new.py", delete, fixture.code_hash())
    assert "new.py" not in fixture.files


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_id", "other"),
        ("workspace_id", "other"),
        ("code_hash", "fake"),
        ("initial_hash", "fake"),
        ("synthetic", False),
        ("allowed_files", ["tests.py"]),
        ("fixture_result_index", -1),
        ("fixture_result_index", True),
        ("fixture_results_hash", "fake"),
    ],
)
def test_checkpoint_identity_and_integrity_rejection(field, value):
    fixture = backend()
    state = copy.deepcopy(fixture.export_state())
    state[field] = value
    with pytest.raises(BackendError):
        fixture.restore_state(state)
    assert fixture.read_file("a.py") == "old\n"


def test_readonly_source_cannot_be_changed_even_with_recomputed_hash():
    fixture = backend()
    state = fixture.export_state()
    state["files"]["tests.py"] = "ZXZpbA=="
    state["code_hash"] = source_hash({"a.py": b"old\n", "tests.py": b"evil"})
    with pytest.raises(BackendError):
        fixture.restore_state(state)
    assert fixture.read_file("tests.py") == "read only\n"


def test_zero_deadline_preserves_fixture_test_schedule():
    fixture = backend()
    assert fixture.run_public_tests_limited("public", 0).status == "TIMEOUT"
    assert fixture.run_public_tests_limited("public", 1).status == "TEST_FAILED"


def test_fixture_only_newly_authorized_absent_files_read_empty():
    fixture = backend()
    assert fixture.read_file("new.py") == ""
    remove = "--- a/a.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
    fixture.apply_patch("a.py", remove, fixture.code_hash())
    with pytest.raises(BackendError) as error:
        fixture.read_file("a.py")
    assert error.value.code == ErrorCode.TOOL_ERROR
    with pytest.raises(BackendError) as error:
        fixture.read_file("unknown.py")
    assert error.value.code == ErrorCode.PERMISSION_DENIED
