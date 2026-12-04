"""Official SWE-Gym and SWE-bench Verified container grader adapter."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from copatch_rl.contracts import GraderResult, PatchArtifact, TaskSpec
from copatch_rl.execution.project import CheckResult, _run_process

START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"
STAGE_ERROR_PREFIX = "COPATCH_STAGE_ERROR="


@dataclass(frozen=True)
class GraderExtra:
    """Host-only test patch and evaluation script metadata loaded from grader_assets."""

    instance_id: str
    test_patch: str = ""
    eval_script: str = ""
    log_parser: str = ""
    environment_setup_commit: str = ""
    version: str = ""


ContainerGraderRunner = Callable[[str, Path, int], CheckResult]


def load_grader_extras(path: Path) -> dict[str, GraderExtra]:
    """Load host-only grader metadata JSONL keyed by instance_id."""
    extras: dict[str, GraderExtra] = {}
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = str(row["instance_id"])
            extras[iid] = GraderExtra(
                instance_id=iid,
                test_patch=str(row.get("test_patch") or ""),
                eval_script=str(row.get("eval_script") or ""),
                log_parser=str(row.get("log_parser") or ""),
                environment_setup_commit=str(row.get("environment_setup_commit") or ""),
                version=str(row.get("version") or ""),
            )
    return extras


def _extract_test_section(output: str) -> str:
    start_idx = output.find(START_TEST_OUTPUT)
    if start_idx != -1:
        after_start = output[start_idx + len(START_TEST_OUTPUT) :]
        # Skip the rest of the marker line itself.
        nl = after_start.find("\n")
        after_start = after_start[nl + 1 :] if nl != -1 else after_start
        end_idx = after_start.find(END_TEST_OUTPUT)
        return after_start[:end_idx] if end_idx != -1 else after_start
    return output


def parse_pytest_log(output: str) -> dict[str, str]:
    """Parse pytest -rA / verbose output into {node_id: status}."""
    statuses: dict[str, str] = {}
    summary_re = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(\S+)(?:\s+-.*)?$")
    verbose_re = re.compile(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\b")
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = summary_re.match(line)
        if match is not None:
            status, test_id = match.group(1), match.group(2)
            statuses[test_id] = status
            continue
        match = verbose_re.match(line)
        if match is not None:
            test_id, status = match.group(1), match.group(2)
            statuses[test_id] = status
    return statuses


def parse_django_log(output: str) -> dict[str, str]:
    """Parse Django unittest verbosity-2 output into {test_label: status}."""
    statuses: dict[str, str] = {}
    outcome_pat = r"(ok|FAIL|ERROR|skipped|expected failure|unexpected success)"
    single_line = re.compile(rf"^(\S+\s+\([^)]+\))\s+\.\.\.\s+{outcome_pat}\b")
    pending_test: str | None = None
    header_only = re.compile(r"^(\S+\s+\([^)]+\))\s*$")
    tail_status = re.compile(rf".*\.\.\.\s+{outcome_pat}\b")
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = single_line.match(line)
        if match is not None:
            statuses[match.group(1)] = _normalize_unittest_status(match.group(2))
            pending_test = None
            continue
        h_match = header_only.match(line)
        if h_match is not None:
            pending_test = h_match.group(1)
            continue
        if pending_test is not None:
            t_match = tail_status.match(line)
            if t_match is not None:
                statuses[pending_test] = _normalize_unittest_status(t_match.group(1))
                pending_test = None
    return statuses


def _normalize_unittest_status(raw: str) -> str:
    lowered = raw.lower()
    if lowered == "ok":
        return "PASSED"
    if lowered == "fail":
        return "FAILED"
    if lowered == "error":
        return "ERROR"
    if lowered == "skipped":
        return "SKIPPED"
    if lowered == "expected failure":
        return "XFAIL"
    return "FAILED"


def parse_sympy_log(output: str) -> dict[str, str]:
    """Parse SymPy bin/test output (`test_name ok|F|E|X|s`)."""
    statuses: dict[str, str] = {}
    sympy_re = re.compile(r"^(test_\S+)\s+(ok|F|E|X|s|f)\b")
    for raw_line in output.splitlines():
        line = raw_line.strip()
        match = sympy_re.match(line)
        if match is None:
            continue
        name, code = match.group(1), match.group(2)
        if code == "ok":
            statuses[name] = "PASSED"
        elif code in ("F", "f"):
            statuses[name] = "FAILED"
        elif code == "E":
            statuses[name] = "ERROR"
        elif code == "X":
            statuses[name] = "XFAIL"
        elif code == "s":
            statuses[name] = "SKIPPED"
    return statuses


def parse_eval_log(output: str, *, log_parser: str = "") -> dict[str, str]:
    """Dispatch official container test log parsing by benchmark parser name."""
    section = _extract_test_section(output)
    if log_parser == "parse_log_django":
        return parse_django_log(section)
    if log_parser == "parse_log_sympy":
        return parse_sympy_log(section)
    return parse_pytest_log(section)


def _match_test_passed(test_id: str, statuses: Mapping[str, str]) -> bool:
    if test_id in statuses:
        return statuses[test_id] in ("PASSED", "XFAIL")
    # Some pytest outputs strip or include trailing bracket arguments or leading "./".
    normalized = test_id.removeprefix("./")
    if normalized in statuses:
        return statuses[normalized] in ("PASSED", "XFAIL")
    return False


def _build_swe_gym_runner_script(base_commit: str, has_test_patch: bool) -> str:
    err_reset = "{ echo 'COPATCH_STAGE_ERROR=BASE_RESET_FAILED'; exit 12; }"
    err_cand = "{ echo 'COPATCH_STAGE_ERROR=CANDIDATE_APPLY_FAILED'; exit 10; }"
    err_test = "{ echo 'COPATCH_STAGE_ERROR=TEST_PATCH_APPLY_FAILED'; exit 11; }"
    pytest_snippet = (
        "import pathlib, subprocess, sys; "
        "p = pathlib.Path('/eval/test_ids.txt'); "
        "ids = [l.strip() for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]; "
        "sys.exit(subprocess.call(['pytest', '-rA', '--tb=short', '-o', 'addopts=', *ids]))"
    )
    lines = [
        "#!/bin/bash",
        "set -u",
        "if [ -f /opt/miniconda3/bin/activate ]; then",
        "  source /opt/miniconda3/bin/activate",
        "  conda activate testbed || true",
        "fi",
        "cd /testbed || { echo 'COPATCH_STAGE_ERROR=MISSING_TESTBED'; exit 12; }",
        "git config --global --add safe.directory /testbed",
        f"git reset --hard {base_commit} || {err_reset}",
        "git clean -fdx >/dev/null 2>&1 || true",
        f"git apply --verbose /eval/candidate.patch || {err_cand}",
    ]
    if has_test_patch:
        lines.append(f"git apply --verbose /eval/test.patch || {err_test}")
    lines.extend(
        [
            f": '{START_TEST_OUTPUT}'",
            f"echo '{START_TEST_OUTPUT}'",
            f'python -c "{pytest_snippet}"',
            "TEST_RC=$?",
            f"echo '{END_TEST_OUTPUT}'",
            "exit $TEST_RC",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_verified_wrapper_script(base_commit: str) -> str:
    err_reset = "{ echo 'COPATCH_STAGE_ERROR=BASE_RESET_FAILED'; exit 12; }"
    err_cand = "{ echo 'COPATCH_STAGE_ERROR=CANDIDATE_APPLY_FAILED'; exit 10; }"
    return (
        "\n".join(
            [
                "#!/bin/bash",
                "set -u",
                "cd /testbed || { echo 'COPATCH_STAGE_ERROR=MISSING_TESTBED'; exit 12; }",
                "git config --global --add safe.directory /testbed",
                f"git reset --hard {base_commit} || {err_reset}",
                "git clean -fdx >/dev/null 2>&1 || true",
                f"git apply --verbose /eval/candidate.patch || {err_cand}",
                "bash /eval/official_eval.sh",
                "exit $?",
            ]
        )
        + "\n"
    )


def run_grader_docker(
    image_tag: str,
    eval_dir: Path,
    timeout_s: int,
    *,
    memory: str = "6g",
    cpus: str = "2",
) -> CheckResult:
    """Execute /eval/run_grade.sh inside an offline, isolated official SWE container."""
    name = "copatch-grade-" + uuid.uuid4().hex[:12]
    eval_src = str(eval_dir.resolve()).replace('"', '""')
    argv = [
        "docker",
        "run",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--log-driver=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={cpus}",
        f"--memory={memory}",
        f"--memory-swap={memory}",
        "--mount",
        f'type=bind,"source={eval_src}",target=/eval,readonly',
        "--entrypoint",
        "/bin/bash",
        "--",
        image_tag,
        "/eval/run_grade.sh",
    ]
    try:
        try:
            return _run_process(argv, timeout=timeout_s, max_bytes=2 * 1024 * 1024)
        except subprocess.TimeoutExpired:
            return CheckResult(124, "COPATCH_STAGE_ERROR=TIMEOUT")
    finally:
        _run_process(["docker", "rm", "--force", "--volumes", name], timeout=10)


def grade_patch_in_container(
    task: TaskSpec,
    patch: PatchArtifact,
    *,
    extra: GraderExtra | None = None,
    runner: ContainerGraderRunner | None = None,
    timeout_s: int = 300,
) -> GraderResult:
    """Grade one verified PatchArtifact in its official SWE Docker container.

    Enforces v3 fault isolation:
    - Unverified patch or identity mismatch -> DELIVERY_FAULT (never model 0 score).
    - Verified empty patch -> EMPTY_PATCH (model 0 code score without starting Docker).
    - Missing image/test specs, container timeout, or test_patch error -> INFRA_ERROR.
    """
    if (
        not patch.apply_verified
        or patch.instance_id != task.instance_id
        or patch.base_commit != task.base_commit
    ):
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="DELIVERY_FAULT",
            error_detail=patch.verification_error or "patch failed delivery verification",
        )

    if patch.is_empty:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="EMPTY_PATCH",
            no_regression_tests=(len(task.pass_to_pass) == 0),
        )

    if not task.image_tag:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=None,
            status="INFRA_ERROR",
            error_detail="task has no Docker image_tag",
        )
    if not task.fail_to_pass:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail="task has empty fail_to_pass specification",
        )

    eval_script = extra.eval_script if extra is not None else ""
    test_patch = extra.test_patch if extra is not None else ""
    log_parser = extra.log_parser if extra is not None else ""

    with tempfile.TemporaryDirectory(prefix="copatch-grade-") as staging:
        eval_dir = Path(staging)
        (eval_dir / "candidate.patch").write_text(patch.patch_text, encoding="utf-8")
        if eval_script.strip():
            (eval_dir / "official_eval.sh").write_text(eval_script, encoding="utf-8")
            script = _build_verified_wrapper_script(task.base_commit)
        else:
            if test_patch.strip():
                (eval_dir / "test.patch").write_text(test_patch, encoding="utf-8")
            all_ids = [*task.fail_to_pass, *task.pass_to_pass]
            (eval_dir / "test_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
            script = _build_swe_gym_runner_script(
                task.base_commit, has_test_patch=bool(test_patch.strip())
            )
        (eval_dir / "run_grade.sh").write_text(script, encoding="utf-8")

        exec_fn = runner if runner is not None else run_grader_docker
        try:
            result = exec_fn(task.image_tag, eval_dir, timeout_s)
        except Exception as exc:
            return GraderResult(
                instance_id=task.instance_id,
                base_commit=task.base_commit,
                patch_sha256=patch.patch_sha256,
                image_tag=task.image_tag,
                status="INFRA_ERROR",
                error_detail=f"container grader exception: {exc}",
            )

    stage_err = _extract_stage_error(result.output)
    if stage_err == "CANDIDATE_APPLY_FAILED":
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="DELIVERY_FAULT",
            error_detail="verified candidate patch failed git apply inside container",
        )
    if stage_err is not None or result.returncode == 124:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=stage_err or f"container timed out after {timeout_s}s",
        )

    statuses = parse_eval_log(result.output, log_parser=log_parser)
    if not statuses and result.returncode != 0 and START_TEST_OUTPUT not in result.output:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=(
                "container exited before test output started: " + result.output[:400].strip()
            ),
        )

    f2p_passed = sum(1 for tid in task.fail_to_pass if _match_test_passed(tid, statuses))
    f2p_total = len(task.fail_to_pass)
    p2p_passed = sum(1 for tid in task.pass_to_pass if _match_test_passed(tid, statuses))
    p2p_total = len(task.pass_to_pass)
    no_reg = p2p_total == 0
    resolved = f2p_passed == f2p_total and (no_reg or p2p_passed == p2p_total)

    return GraderResult(
        instance_id=task.instance_id,
        base_commit=task.base_commit,
        patch_sha256=patch.patch_sha256,
        image_tag=task.image_tag,
        status="GRADED",
        f2p_passed=f2p_passed,
        f2p_total=f2p_total,
        p2p_passed=p2p_passed,
        p2p_total=p2p_total,
        no_regression_tests=no_reg,
        resolved=resolved,
    )


def _extract_stage_error(output: str) -> str | None:
    for line in output.splitlines():
        if STAGE_ERROR_PREFIX in line:
            _, _, code = line.partition(STAGE_ERROR_PREFIX)
            return code.strip()
    return None


def make_container_grader(
    tasks_by_id: Mapping[str, TaskSpec],
    extras_by_id: Mapping[str, GraderExtra],
    *,
    runner: ContainerGraderRunner | None = None,
    timeout_s: int = 300,
) -> Callable[[PatchArtifact], GraderResult]:
    """Bind a Stage 0 task + grader-extra map into a `Grade` callback for reward/rollout."""

    def _grade(patch: PatchArtifact) -> GraderResult:
        task = tasks_by_id.get(patch.instance_id)
        if task is None:
            return GraderResult(
                instance_id=patch.instance_id,
                base_commit=patch.base_commit,
                patch_sha256=patch.patch_sha256,
                image_tag=patch.image_tag,
                status="INFRA_ERROR",
                error_detail=f"unknown task instance_id: {patch.instance_id}",
            )
        return grade_patch_in_container(
            task,
            patch,
            extra=extras_by_id.get(task.instance_id),
            runner=runner,
            timeout_s=timeout_s,
        )

    return _grade
