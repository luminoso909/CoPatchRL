import sys
from pathlib import Path

import pytest

from copatch_rl.contracts import Difficulty, PatchArtifact, TaskSpec
from copatch_rl.execution.grader import GraderExtra, grade_patch_in_container
from copatch_rl.execution.project import CheckResult


@pytest.mark.skipif(sys.platform != "linux", reason="Linux bind mount permissions")
def test_grader_mount_is_readable_inside_private_parent() -> None:
    task = TaskSpec(
        instance_id="moto__1",
        repo="getmoto/moto",
        base_commit="abc123",
        problem_statement="bug",
        split="train",
        source="swe_gym_lite",
        image_tag="xingyaoww/sweb.eval.x86_64.moto_s_1:latest",
        difficulty=Difficulty.EASY,
        difficulty_basis="patch_size",
        fail_to_pass=("tests/test_a.py::test_fix", "tests/test_a.py::test_other"),
        pass_to_pass=(),
    )
    valid_patch = PatchArtifact(
        instance_id="moto__1",
        base_commit="abc123",
        patch_text="diff --git a/x.py b/x.py\n+1\n",
        patch_sha256="deadbeef",
        is_empty=False,
        apply_verified=True,
    )

    checked = []

    def inspect_mount(image: str, directory: Path, timeout: int) -> CheckResult:
        assert directory.parent.stat().st_mode & 0o077 == 0
        assert directory.stat().st_mode & 0o005 == 0o005
        for name in ("run_grade.sh", "candidate.patch", "test.patch"):
            assert (directory / name).stat().st_mode & 0o004
        checked.append(directory)
        return CheckResult(1, "")

    grade_patch_in_container(
        task,
        valid_patch,
        extra=GraderExtra(instance_id=task.instance_id, test_patch="test patch"),
        runner=inspect_mount,
    )
    assert len(checked) == 1
    assert not checked[0].exists()
