"""Official SWE-Gym and SWE-bench Verified container grader adapter.

Aligned with pinned upstream evaluation rules:
- SWE-Gym/SWE-Bench-Package@16dd480cce9b27bf111a362d280881c6def5d2a7
- SWE-bench/SWE-bench@02e7a74ffd0b707aab73d203fe87bdc7c76afc8e
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from copatch_rl.contracts import GraderResult, PatchArtifact, TaskSpec
from copatch_rl.execution.project import HYDRA_GENERATED, CheckResult, _run_process

START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"
STAGE_ERROR_PREFIX = "COPATCH_STAGE_ERROR="
TEST_EXIT_CODE_PREFIX = "COPATCH_TEST_EXIT_CODE="
_APPLY_CANDIDATE = (
    "git apply --verbose /eval/candidate.patch || "
    "{ echo 'COPATCH_STAGE_ERROR=CANDIDATE_APPLY_FAILED'; exit 10; }"
)

UPSTREAM_SWE_GYM_REV = "16dd480cce9b27bf111a362d280881c6def5d2a7"
UPSTREAM_SWE_BENCH_REV = "02e7a74ffd0b707aab73d203fe87bdc7c76afc8e"

_TEST_STATUS_VALUES: tuple[str, ...] = (
    "PASSED",
    "FAILED",
    "ERROR",
    "SKIPPED",
    "XFAIL",
    "XPASS",
)
_SKIP_SUMMARY_COUNT = re.compile(r"^\[\d+\]$")
_ANSI_ESCAPES = "".join(chr(code) for code in range(1, 32))
_ANSI_TRANSLATOR = str.maketrans("", "", _ANSI_ESCAPES)
_NON_TEST_EXTS: tuple[str, ...] = (
    ".json",
    ".png",
    ".csv",
    ".txt",
    ".md",
    ".jpg",
    ".jpeg",
    ".pkl",
    ".yml",
    ".yaml",
    ".toml",
)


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
LogParserFn = Callable[[str], dict[str, str]]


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


def _is_skip_summary(status: str, name: str) -> bool:
    return status == "SKIPPED" and bool(_SKIP_SUMMARY_COUNT.match(name))


def _extract_test_section(output: str) -> tuple[str, bool]:
    """Extract content strictly bounded by START_TEST_OUTPUT and END_TEST_OUTPUT."""
    start_idx = output.find(START_TEST_OUTPUT)
    if start_idx == -1:
        return "", False
    after_start = output[start_idx + len(START_TEST_OUTPUT) :]
    nl = after_start.find("\n")
    after_start = after_start[nl + 1 :] if nl != -1 else after_start
    end_idx = after_start.find(END_TEST_OUTPUT)
    if end_idx == -1:
        return "", False
    return after_start[:end_idx], True


def parse_log_pytest(log: str) -> dict[str, str]:
    """Upstream SWE-bench / SWE-Gym pytest parser."""
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        if any(line.startswith(st) for st in _TEST_STATUS_VALUES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) <= 1 or _is_skip_summary(parts[0], parts[1]):
                continue
            statuses[parts[1]] = parts[0]
    return statuses


def parse_log_pytest_options(log: str) -> dict[str, str]:
    """Upstream SWE-bench parser for pytest with [option] path normalization (requests, pylint)."""
    option_pattern = re.compile(r"(.*?)\[(.*)\]")
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        if any(line.startswith(st) for st in _TEST_STATUS_VALUES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) <= 1 or _is_skip_summary(parts[0], parts[1]):
                continue
            match = option_pattern.search(parts[1])
            if match is not None:
                main_part, option = match.groups()
                if option.startswith("/") and not option.startswith("//") and "*" not in option:
                    option = "/" + option.split("/")[-1]
                test_name = f"{main_part}[{option}]"
            else:
                test_name = parts[1]
            statuses[test_name] = parts[0]
    return statuses


def parse_log_pytest_v2(log: str) -> dict[str, str]:
    """Upstream SWE-bench pytest v2 parser (astropy, scikit-learn, sphinx)."""
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        line = re.sub(r"\[(\d+)m", "", line).translate(_ANSI_TRANSLATOR)
        if any(line.startswith(st) for st in _TEST_STATUS_VALUES):
            if line.startswith("FAILED"):
                line = line.split(" - ", 1)[0]
            parts = line.split()
            if len(parts) >= 2 and not _is_skip_summary(parts[0], parts[1]):
                statuses[" ".join(parts[1:])] = parts[0]
        elif any(line.endswith(st) for st in _TEST_STATUS_VALUES):
            parts = line.split()
            if len(parts) >= 2:
                statuses[" ".join(parts[:-1])] = parts[-1]
    return statuses


def parse_log_matplotlib(log: str) -> dict[str, str]:
    """Upstream SWE-bench matplotlib parser (normalizes MouseButton enum reprs)."""
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        line = line.replace("MouseButton.LEFT", "1").replace("MouseButton.RIGHT", "3")
        if any(line.startswith(st) for st in _TEST_STATUS_VALUES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) <= 1 or _is_skip_summary(parts[0], parts[1]):
                continue
            statuses[parts[1]] = parts[0]
    return statuses


def parse_log_pytest_pydantic(log: str) -> dict[str, str]:
    """Upstream SWE-Gym pydantic parser (strips ANSI escapes and FAILED [...] progress tags)."""
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        line = re.sub(r"\[(\d+)m", "", line).translate(_ANSI_TRANSLATOR)
        line = re.sub(r"FAILED\s*\[.*?\]", "FAILED", line)
        if any(line.startswith(st) for st in _TEST_STATUS_VALUES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) >= 2 and not _is_skip_summary(parts[0], parts[1]):
                statuses[parts[1]] = parts[0]
        elif any(line.endswith(st) for st in _TEST_STATUS_VALUES):
            parts = line.split()
            if len(parts) >= 2:
                statuses[parts[0]] = parts[-1]
    return statuses


def parse_log_seaborn(log: str) -> dict[str, str]:
    """Upstream SWE-bench seaborn parser."""
    statuses: dict[str, str] = {}
    for line in log.split("\n"):
        parts = line.split()
        if len(parts) < 2:
            continue
        if line.startswith("FAILED"):
            statuses[parts[1]] = "FAILED"
        elif " PASSED " in line and parts[1] == "PASSED":
            statuses[parts[0]] = "PASSED"
        elif line.startswith("PASSED"):
            statuses[parts[1]] = "PASSED"
    return statuses


def parse_log_django(log: str) -> dict[str, str]:
    """Upstream SWE-bench Django unittest verbosity-2 parser."""
    statuses: dict[str, str] = {}
    prev_test: str | None = None
    pass_suffixes = (" ... ok", " ... OK", " ...  OK")

    for raw_line in log.split("\n"):
        line = raw_line.strip()
        if "--version is equivalent to version" in line:
            statuses["--version is equivalent to version"] = "PASSED"
        if " ... " in line:
            prev_test = line.split(" ... ")[0]
        for suffix in pass_suffixes:
            if line.endswith(suffix):
                if line.startswith("Applying sites.0002_alter_domain_unique...test_no_migrations"):
                    line = line.split("...", 1)[-1].strip()
                statuses[line.rsplit(suffix, 1)[0]] = "PASSED"
                break
        if " ... skipped" in line:
            statuses[line.split(" ... skipped")[0]] = "SKIPPED"
        if line.endswith(" ... FAIL"):
            statuses[line.split(" ... FAIL")[0]] = "FAILED"
        if line.startswith("FAIL:") and len(line.split()) >= 2:
            statuses[line.split()[1].strip()] = "FAILED"
        if line.endswith(" ... ERROR"):
            statuses[line.split(" ... ERROR")[0]] = "ERROR"
        if line.startswith("ERROR:") and len(line.split()) >= 2:
            statuses[line.split()[1].strip()] = "ERROR"
        if line.lstrip().startswith("ok") and prev_test is not None:
            statuses[prev_test] = "PASSED"

    multiline_patterns = (
        r"^(.*?)\s\.\.\.\sTesting\ against\ Django\ installed\ in\ ((?s:.*?))\ silenced\)\.\nok$",
        r"^(.*?)\s\.\.\.\sInternal\ Server\ Error:\ \/(.*)\/\nok$",
        r"^(.*?)\s\.\.\.\sSystem check identified no issues \(0 silenced\)\nok$",
    )
    for pattern in multiline_patterns:
        for match in re.finditer(pattern, log, re.MULTILINE):
            statuses[match.group(1)] = "PASSED"
    return statuses


def parse_log_sympy(log: str) -> dict[str, str]:
    """Upstream SWE-bench / SWE-Gym SymPy bin/test parser."""
    statuses: dict[str, str] = {}
    for match in re.findall(r"(_*) (.*)\.py:(.*) (_*)", log):
        statuses[f"{match[1]}.py:{match[2]}"] = "FAILED"
    for raw_line in log.split("\n"):
        line = raw_line.strip()
        if not line.startswith("test_"):
            continue
        if line.endswith("[FAIL]") or line.endswith("[OK]"):
            line = line[: line.rfind("[")].strip()
        if line.endswith(" E"):
            statuses[line.split()[0]] = "ERROR"
        elif line.endswith(" F"):
            statuses[line.split()[0]] = "FAILED"
        elif line.endswith(" ok"):
            statuses[line.split()[0]] = "PASSED"
    return statuses


LOG_PARSER_REGISTRY: dict[str, LogParserFn] = {
    "parse_log_pytest": parse_log_pytest,
    "parse_log_pytest_options": parse_log_pytest_options,
    "parse_log_pytest_v2": parse_log_pytest_v2,
    "parse_log_pytest_pydantic": parse_log_pytest_pydantic,
    "parse_log_matplotlib": parse_log_matplotlib,
    "parse_log_django": parse_log_django,
    "parse_log_sympy": parse_log_sympy,
    "parse_log_seaborn": parse_log_seaborn,
    # Official SWE-bench Verified repo aliases
    "parse_log_xarray": parse_log_pytest,
    "parse_log_flask": parse_log_pytest,
    "parse_log_requests": parse_log_pytest_options,
    "parse_log_pylint": parse_log_pytest_options,
    "parse_log_astropy": parse_log_pytest_v2,
    "parse_log_scikit": parse_log_pytest_v2,
    "parse_log_sphinx": parse_log_pytest_v2,
    # Official SWE-Gym repo aliases
    "parse_log_mypy": parse_log_pytest,
    "parse_log_moto": parse_log_pytest,
    "parse_log_conan": parse_log_pytest,
    "parse_log_dvc": parse_log_pytest,
    "parse_log_hydra": parse_log_pytest,
    "parse_log_pydantic": parse_log_pytest_pydantic,
}

MAP_REPO_TO_PARSER: dict[str, str] = {
    "astropy/astropy": "parse_log_astropy",
    "django/django": "parse_log_django",
    "matplotlib/matplotlib": "parse_log_matplotlib",
    "mwaskom/seaborn": "parse_log_seaborn",
    "pallets/flask": "parse_log_flask",
    "psf/requests": "parse_log_requests",
    "pydata/xarray": "parse_log_xarray",
    "pylint-dev/pylint": "parse_log_pylint",
    "pytest-dev/pytest": "parse_log_pytest",
    "scikit-learn/scikit-learn": "parse_log_scikit",
    "sphinx-doc/sphinx": "parse_log_sphinx",
    "sympy/sympy": "parse_log_sympy",
    "getmoto/moto": "parse_log_moto",
    "python/mypy": "parse_log_mypy",
    "iterative/dvc": "parse_log_dvc",
    "pydantic/pydantic": "parse_log_pydantic",
    "conan-io/conan": "parse_log_conan",
    "facebookresearch/hydra": "parse_log_hydra",
}


def resolve_log_parser(log_parser: str = "", *, repo: str = "") -> LogParserFn:
    """Resolve upstream parser function by explicit name, then repo fallback."""
    key = log_parser.strip()
    if key:
        if key not in LOG_PARSER_REGISTRY:
            raise ValueError(f"Unsupported upstream log parser: {key!r}")
        return LOG_PARSER_REGISTRY[key]
    repo_key = repo.strip().lower()
    if repo_key in MAP_REPO_TO_PARSER:
        return LOG_PARSER_REGISTRY[MAP_REPO_TO_PARSER[repo_key]]
    return parse_log_pytest


def parse_eval_log(output: str, *, log_parser: str = "", repo: str = "") -> dict[str, str]:
    """Parse test statuses from the bounded test section (falling back to full output)."""
    parser_fn = resolve_log_parser(log_parser, repo=repo)
    section, has_markers = _extract_test_section(output)
    if has_markers:
        parsed = parser_fn(section)
        return parsed if parsed else parser_fn(output)
    return parser_fn(output)


def _resolve_case(case: str, statuses: Mapping[str, str]) -> str | None:
    """Upstream SWE-bench case lookup with truncated-parameter prefix fallback."""
    if case in statuses:
        return case
    normalized = case.removeprefix("./")
    if normalized in statuses:
        return normalized
    if case.count("[") > case.count("]"):
        matches = [key for key in statuses if key.startswith(case)]
        passing = {"PASSED", "XFAIL"}
        if matches and len({statuses[key] in passing for key in matches}) == 1:
            return matches[0]
    return None


def _test_passed(case: str, statuses: Mapping[str, str]) -> bool:
    key = _resolve_case(case, statuses)
    return key is not None and statuses[key] in ("PASSED", "XFAIL")


def _test_maintained(case: str, statuses: Mapping[str, str]) -> bool:
    """Upstream P2P semantics: SKIPPED is not a regression (unlike F2P)."""
    key = _resolve_case(case, statuses)
    return key is not None and statuses[key] in ("PASSED", "XFAIL", "SKIPPED")


def get_swe_gym_test_directives(test_patch: str) -> list[str]:
    """Extract unique test file paths from a SWE-Gym test_patch (filtering non-test files)."""
    seen: list[str] = []
    for path in re.findall(r"diff --git a/.* b/(.*)", test_patch):
        cleaned = path.strip()
        if not cleaned or any(cleaned.endswith(ext) for ext in _NON_TEST_EXTS):
            continue
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


def _mypy_uses_n0(version: str) -> bool:
    """Upstream SWE-Gym mypy uses -n0 for versions <= 1.6 and omits it for 1.7..1.11."""
    cleaned = version.strip()
    if not cleaned:
        return True
    try:
        parts = tuple(int(part) for part in cleaned.split(".")[:2])
    except ValueError:
        return True
    return parts < (1, 7)


def build_swe_gym_test_command(
    repo: str,
    version: str,
    test_patch: str,
    *,
    fallback_test_ids: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Return (extra_env_shell_lines, shell_test_command) aligned with upstream SWE-Gym."""
    repo_l = repo.strip().lower()
    env_lines: list[str] = []

    if repo_l == "python/mypy":
        cases = re.findall(r"\[case ([^\]]+)\]", test_patch)
        base = "pytest -n0 -rA -k" if _mypy_uses_n0(version) else "pytest -rA -k"
        if cases:
            expr = " or ".join(dict.fromkeys(cases))
            return env_lines, f"{base} {shlex.quote(expr)}"
        directives = get_swe_gym_test_directives(test_patch)
        targets = directives or list(fallback_test_ids)
        base_fallback = "pytest -n0 -rA" if _mypy_uses_n0(version) else "pytest -rA"
        return env_lines, " ".join([base_fallback, *(shlex.quote(t) for t in targets)])

    if repo_l == "getmoto/moto":
        base_cmd = "pytest -n0 -rA"
    elif repo_l == "conan-io/conan":
        env_lines.append("export PYTHONPATH=${PYTHONPATH:-}:$(pwd)")
        base_cmd = "pytest -n0 -rA"
    elif repo_l == "pydantic/pydantic":
        base_cmd = "pytest -rA --tb=short -vv -o console_output_style=classic --no-header"
    elif repo_l == "facebookresearch/hydra":
        base_cmd = "pytest -rA --tb=long"
    else:
        base_cmd = "pytest -rA"

    directives = get_swe_gym_test_directives(test_patch)
    targets = directives or list(fallback_test_ids)
    if targets:
        return env_lines, " ".join([base_cmd, *(shlex.quote(t) for t in targets)])
    return env_lines, base_cmd


def _build_swe_gym_runner_script(
    *,
    repo: str,
    version: str,
    base_commit: str,
    test_patch: str,
    fallback_test_ids: Sequence[str],
) -> str:
    err_reset = "{ echo 'COPATCH_STAGE_ERROR=BASE_RESET_FAILED'; exit 12; }"
    err_test = "{ echo 'COPATCH_STAGE_ERROR=TEST_PATCH_APPLY_FAILED'; exit 11; }"
    extra_env, test_cmd = build_swe_gym_test_command(
        repo, version, test_patch, fallback_test_ids=fallback_test_ids
    )
    clean_setup = []
    clean = "git clean -fdx >/dev/null 2>&1 || true"
    if repo.lower() == "facebookresearch/hydra":
        # Keep only image-built ANTLR modules belonging to this exact base revision.
        clean_setup = [
            "clean_flags=(-fdx)",
            f'if [[ "$(git rev-parse HEAD)" == {base_commit} ]]; then',
            f"  for file in {' '.join(HYDRA_GENERATED)}; do",
            '    [[ -f "$file" && ! -L "$file" ]] && git check-ignore -q -- "$file" &&',
            '      head -1 "$file" | grep -q "^# Generated from .* by ANTLR " &&',
            '      clean_flags+=(-e "/$file")',
            "  done",
            "fi",
        ]
        clean = 'git clean "${clean_flags[@]}" >/dev/null || ' + err_reset

    lines = [
        "#!/bin/bash",
        "set -u",
        "if [ -f /opt/miniconda3/bin/activate ]; then",
        "  source /opt/miniconda3/bin/activate",
        "  conda activate testbed || true",
        "fi",
        "cd /testbed || { echo 'COPATCH_STAGE_ERROR=MISSING_TESTBED'; exit 12; }",
        *extra_env,
        "git config --global --add safe.directory /testbed",
        *clean_setup,
        f"git reset --hard {base_commit} || {err_reset}",
        clean,
        _APPLY_CANDIDATE,
    ]
    if test_patch.strip():
        lines.append(f"git apply --verbose /eval/test.patch || {err_test}")
    lines.extend(
        [
            f"echo '{START_TEST_OUTPUT}'",
            test_cmd,
            "TEST_RC=$?",
            f"echo '{END_TEST_OUTPUT}'",
            f"echo '{TEST_EXIT_CODE_PREFIX}'\"$TEST_RC\"",
            "exit $TEST_RC",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_verified_wrapper_script(base_commit: str) -> str:
    err_reset = "{ echo 'COPATCH_STAGE_ERROR=BASE_RESET_FAILED'; exit 12; }"
    return (
        "\n".join(
            [
                "#!/bin/bash",
                "set -u",
                "cd /testbed || { echo 'COPATCH_STAGE_ERROR=MISSING_TESTBED'; exit 12; }",
                "git config --global --add safe.directory /testbed",
                f"git reset --hard {base_commit} || {err_reset}",
                "git clean -fdx >/dev/null 2>&1 || true",
                _APPLY_CANDIDATE,
                "bash /eval/official_eval.sh",
                "TEST_RC=$?",
                f"echo '{TEST_EXIT_CODE_PREFIX}'\"$TEST_RC\"",
                "exit $TEST_RC",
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


def _extract_stage_error(output: str) -> str | None:
    for line in output.splitlines():
        if STAGE_ERROR_PREFIX in line:
            _, _, code = line.partition(STAGE_ERROR_PREFIX)
            return code.strip()
    return None


def _extract_test_exit_code(output: str) -> int | None:
    for line in reversed(output.splitlines()):
        if TEST_EXIT_CODE_PREFIX in line:
            _, _, raw = line.partition(TEST_EXIT_CODE_PREFIX)
            try:
                return int(raw.strip())
            except ValueError:
                return None
    return None


def _collection_error(result: CheckResult) -> str | None:
    """Only diagnose explicit pytest collection failures in the bounded test output."""
    if result.returncode != 2 or _extract_stage_error(result.output):
        return None
    section, marked = _extract_test_section(result.output)
    if not marked or _extract_test_exit_code(result.output) not in (None, 2):
        return None
    if not re.search(r"ERROR collecting |errors? during collection", section):
        return None
    match = re.search(
        r"(?m)^(?:E[ \t]+|ERROR .+ - )?"
        r"(ImportError|ModuleNotFoundError|SyntaxError|IndentationError|NameError):",
        section,
    )
    return match[1] if match else None


def _baseline_ran_target(result: CheckResult, task: TaskSpec, parser: LogParserFn) -> bool:
    section, marked = _extract_test_section(result.output)
    rc = result.returncode
    if not marked or rc not in (0, 1) or _extract_stage_error(result.output):
        return False
    if _extract_test_exit_code(result.output) not in (None, rc):
        return False
    if re.search(r"ERROR collecting |errors? during collection", section):
        return False
    # Captured Python logs can resemble pytest's ERROR summary (logger:file.py:line).
    section = re.sub(r"(?m)^ERROR[ \t]+\S+:[^\s:]+\.py:\d+[ \t]+.*$", "", section)
    statuses = parser(section)
    if "ERROR" in statuses.values() or ("FAILED" in statuses.values()) != (rc == 1):
        return False
    return any(
        statuses.get(_resolve_case(case, statuses) or "") in ("PASSED", "FAILED", "XFAIL", "XPASS")
        for case in task.fail_to_pass
    )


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
    - A candidate collection failure is a code zero only after a clean baseline runs a target.
    - Missing markers, empty status map, unexplained collection/usage error (e.g. rc=4/5), or
      inconsistent exit status without failures -> INFRA_ERROR (never model 0 score).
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
    version = extra.version if extra is not None else ""

    try:
        parser_fn = resolve_log_parser(log_parser, repo=task.repo)
    except ValueError as exc:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=str(exc),
        )

    with tempfile.TemporaryDirectory(prefix="copatch-grade-") as staging:
        # Keep the host parent private. Only its child is mounted read-only.
        # A container without DAC_OVERRIDE must be able to traverse that child.
        eval_dir = Path(staging) / "eval"
        eval_dir.mkdir()
        (eval_dir / "candidate.patch").write_text(patch.patch_text, encoding="utf-8")
        if eval_script.strip():
            (eval_dir / "official_eval.sh").write_text(eval_script, encoding="utf-8")
            script = _build_verified_wrapper_script(task.base_commit)
        else:
            if test_patch.strip():
                (eval_dir / "test.patch").write_text(test_patch, encoding="utf-8")
            all_ids = [*task.fail_to_pass, *task.pass_to_pass]
            script = _build_swe_gym_runner_script(
                repo=task.repo,
                version=version,
                base_commit=task.base_commit,
                test_patch=test_patch,
                fallback_test_ids=all_ids,
            )
        (eval_dir / "run_grade.sh").write_text(script, encoding="utf-8")

        eval_dir.chmod(0o755)
        for entry in eval_dir.iterdir():
            entry.chmod(0o644)

        exec_fn = runner if runner is not None else run_grader_docker
        try:
            result = exec_fn(task.image_tag, eval_dir, timeout_s)
            if error := _collection_error(result):
                # A fresh container runs the identical test script without the candidate patch.
                (eval_dir / "candidate.patch").unlink()
                (eval_dir / "run_grade.sh").write_text(
                    script.replace(_APPLY_CANDIDATE + "\n", "", 1), encoding="utf-8"
                )
                baseline = exec_fn(task.image_tag, eval_dir, timeout_s)
        except Exception as exc:
            return GraderResult(
                instance_id=task.instance_id,
                base_commit=task.base_commit,
                patch_sha256=patch.patch_sha256,
                image_tag=task.image_tag,
                status="INFRA_ERROR",
                error_detail=f"container grader exception: {exc}",
            )

    if error:
        attributed = _baseline_ran_target(baseline, task, parser_fn)
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="CANDIDATE_ERROR" if attributed else "INFRA_ERROR",
            no_regression_tests=not task.pass_to_pass,
            error_detail=(
                f"pytest collection {error} (exit={result.returncode}), "
                f"clean baseline ran F2P target={attributed} (exit={baseline.returncode})"
            ),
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

    section, has_markers = _extract_test_section(result.output)
    if not has_markers:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=(
                "incomplete container test log (missing START/END markers): "
                + result.output[:300].strip()
            ),
        )

    statuses = parser_fn(section)

    test_exit = _extract_test_exit_code(result.output)
    effective_rc = result.returncode if test_exit is None else test_exit

    if not statuses:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=(
                f"no parsable test statuses produced (exit={effective_rc}): "
                + section[:300].strip()
            ),
        )

    has_failure_or_error = any(st in ("FAILED", "ERROR") for st in statuses.values())
    if effective_rc not in (0, 1) or (effective_rc == 1 and not has_failure_or_error):
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=f"test run did not complete normally (exit={effective_rc})",
        )

    expected_all = (*task.fail_to_pass, *task.pass_to_pass)
    matched_expected = sum(1 for tid in expected_all if _resolve_case(tid, statuses) is not None)
    if matched_expected == 0:
        return GraderResult(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            patch_sha256=patch.patch_sha256,
            image_tag=task.image_tag,
            status="INFRA_ERROR",
            error_detail=f"no expected F2P/P2P test IDs matched (exit={effective_rc})",
        )

    f2p_passed = sum(1 for tid in task.fail_to_pass if _test_passed(tid, statuses))
    f2p_total = len(task.fail_to_pass)
    p2p_passed = sum(1 for tid in task.pass_to_pass if _test_maintained(tid, statuses))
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
