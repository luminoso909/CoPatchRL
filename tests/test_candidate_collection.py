"""Candidate attribution tests with recorded-style pytest output and no candidate execution."""

from pathlib import Path

import pytest

from copatch_rl.contracts import Difficulty, PatchArtifact, TaskSpec
from copatch_rl.execution.grader import (
    END_TEST_OUTPUT,
    START_TEST_OUTPUT,
    TEST_EXIT_CODE_PREFIX,
    GraderExtra,
    grade_patch_in_container,
)
from copatch_rl.execution.project import CheckResult

TASK = TaskSpec(
    instance_id="fixture-1",
    repo="getmoto/moto",
    base_commit="abc123",
    problem_statement="Fixture",
    split="dev",
    source="local_fixture",
    image_tag="fixture:latest",
    difficulty=Difficulty.EASY,
    difficulty_basis="fixture",
    fail_to_pass=("tests/test_bug.py::test_fix",),
)
PATCH = PatchArtifact(
    instance_id=TASK.instance_id,
    base_commit=TASK.base_commit,
    patch_text="fixture patch",
    patch_sha256="fixture",
    is_empty=False,
    apply_verified=True,
)


def output(rc: int, text: str) -> CheckResult:
    return CheckResult(
        rc, f"{START_TEST_OUTPUT}\n{text}\n{END_TEST_OUTPUT}\n{TEST_EXIT_CODE_PREFIX}{rc}"
    )


def collection(error: str) -> CheckResult:
    return output(
        2,
        f"___ ERROR collecting tests/test_bug.py ___\nE   {error}: broken import\n"
        "ERROR tests/test_bug.py\nInterrupted: 1 error during collection",
    )


@pytest.mark.parametrize("error", ["ImportError", "NameError", "SyntaxError"])
def test_candidate_collection_requires_clean_control(error: str) -> None:
    scripts = []

    def runner(image: str, directory: Path, timeout: int) -> CheckResult:
        assert image == TASK.image_tag
        assert (directory / "test.patch").read_text() == "same tests"
        scripts.append((directory / "run_grade.sh").read_text().splitlines())
        if len(scripts) == 1:
            assert (directory / "candidate.patch").read_text() == PATCH.patch_text
            return collection(error)
        assert not (directory / "candidate.patch").exists()
        return output(1, f"ERROR    dvc:main.py:39 command failed\nFAILED {TASK.fail_to_pass[0]}")

    grade = grade_patch_in_container(
        TASK, PATCH, extra=GraderExtra(TASK.instance_id, test_patch="same tests"), runner=runner
    )
    candidate, baseline = scripts
    assert len(candidate) == len(baseline) + 1
    assert baseline == [s for s in candidate if "/eval/candidate.patch" not in s]
    assert grade.status == "CANDIDATE_ERROR"
    assert error in grade.error_detail
    assert not grade.resolved
    assert (grade.f2p_passed, grade.f2p_total, grade.p2p_passed, grade.p2p_total) == (None,) * 4


@pytest.mark.parametrize(
    "baseline",
    [
        collection("ImportError"),
        output(1, f"ERROR tests/other.py::test_setup\nFAILED {TASK.fail_to_pass[0]}"),
        output(1, f"ERROR collecting tests/other.py\nFAILED {TASK.fail_to_pass[0]}"),
        CheckResult(124, "COPATCH_STAGE_ERROR=TIMEOUT"),
        output(0, "PASSED tests/unrelated.py::test_other"),
        output(0, f"SKIPPED {TASK.fail_to_pass[0]}"),
        CheckResult(1, f"FAILED {TASK.fail_to_pass[0]}"),
    ],
)
def test_inconclusive_baseline_remains_infra(baseline: CheckResult) -> None:
    results = iter([collection("ImportError"), baseline])
    grade = grade_patch_in_container(TASK, PATCH, runner=lambda *_: next(results))
    assert grade.status == "INFRA_ERROR"
    assert grade.f2p_passed is None


@pytest.mark.parametrize(
    "result",
    [
        output(2, "KeyboardInterrupt"),
        collection("OSError"),
        output(4, "ImportError: usage error"),
        output(2, "NameError: no evidence of collection"),
    ],
)
def test_unrelated_failures_do_not_trigger_control(result: CheckResult) -> None:
    calls = []

    def runner(*args):
        calls.append(args)
        return result

    grade = grade_patch_in_container(TASK, PATCH, runner=runner)
    assert grade.status == "INFRA_ERROR"
    assert len(calls) == 1
