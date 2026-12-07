"""Repository workspaces, Git history sanitation, verified patch export, and Tester checks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import selectors
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path, PureWindowsPath
from threading import Lock

from copatch_rl.contracts import PatchArtifact, TesterStatus

_CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_CACHE_SUFFIXES = frozenset({".pyc", ".pyo"})
_TRANSIENT_GIT_REFS = ("FETCH_HEAD", "ORIG_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD")
_MAX_OUTPUT_BYTES = 16_384
_MAX_OVERWRITE_LINES = 100
_MAX_OVERWRITE_BYTES = 8192
HYDRA_GENERATED = tuple(
    f"hydra/grammar/gen/{name}.py"
    for name in (
        "OverrideLexer",
        "OverrideParser",
        "OverrideParserListener",
        "OverrideParserVisitor",
    )
)


class SandboxError(RuntimeError):
    """The container or Git runtime could not reliably execute or clean up a command."""


@dataclass(frozen=True)
class CheckResult:
    returncode: int
    output: str


@dataclass(frozen=True)
class TesterReport:
    __test__ = False

    status: TesterStatus
    summary: str
    base_result: CheckResult | None = None
    candidate_result: CheckResult | None = None
    regression_result: CheckResult | None = None


CommandRunner = Callable[[list[str], Path, Path, int, bool], CheckResult]


def project_path(name: str) -> Path:
    """Validate a safe relative path inside the repository (never touching .git or parent dirs)."""
    if not isinstance(name, str) or "\\" in name or "\0" in name or PureWindowsPath(name).drive:
        raise ValueError("expected a relative repository file path")
    if any(part.casefold() in {"", ".", "..", ".git"} for part in name.split("/")):
        raise ValueError(f"invalid repository path: {name!r}")
    return Path(name)


def _is_cache_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if any(part in _CACHE_DIR_NAMES for part in parts):
        return True
    return Path(rel_posix).suffix in _CACHE_SUFFIXES


def _run_process(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 30,
    max_bytes: int = _MAX_OUTPUT_BYTES,
) -> CheckResult:
    """Run a subprocess with bounded output capture and explicit timeout handling."""
    output = bytearray()
    truncated = False
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as proc:
        assert proc.stdout is not None
        try:
            with selectors.DefaultSelector() as poller:
                poller.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    events = poller.select(remaining)
                    if not events:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    chunk = os.read(proc.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    room = max_bytes - len(output)
                    if room > 0:
                        output.extend(chunk[:room])
                    if len(chunk) > room:
                        truncated = True
            code = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    text = output.decode("utf-8", errors="replace")
    return CheckResult(code, text + ("\n[output truncated]" if truncated else ""))


def _run_git(
    repo_dir: Path,
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[bytes]:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        env=run_env,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _git_checked(
    repo_dir: Path,
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> bytes:
    result = _run_git(repo_dir, args, env=env, timeout=timeout)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise SandboxError(f"git {' '.join(args)} failed ({result.returncode}): {stderr}")
    return result.stdout


def _assert_standalone_git_dir(repo_dir: Path) -> Path:
    """Verify repo_dir owns an independent .git directory (reject linked worktrees/symlinks)."""
    repo_root = repo_dir.expanduser().resolve()
    git_entry = repo_root / ".git"
    if not git_entry.exists():
        raise SandboxError(f"not a git repository: {repo_dir}")
    if git_entry.is_symlink() or not git_entry.is_dir():
        raise SandboxError(
            f"linked git worktree or non-standalone .git is not supported ({git_entry}); "
            "pass a standalone git repository copy"
        )
    expected_git_dir = git_entry.resolve()
    git_dir_raw = _git_checked(repo_root, ["rev-parse", "--git-dir"]).decode("utf-8").strip()
    common_dir_raw = (
        _git_checked(repo_root, ["rev-parse", "--git-common-dir"]).decode("utf-8").strip()
    )
    resolved_git_dir = (repo_root / git_dir_raw).resolve()
    resolved_common_dir = (repo_root / common_dir_raw).resolve()
    if resolved_git_dir != expected_git_dir or resolved_common_dir != expected_git_dir:
        raise SandboxError(
            "git metadata points outside repository root "
            f"(git_dir={resolved_git_dir}, common_dir={resolved_common_dir})"
        )
    alternates = expected_git_dir / "objects" / "info" / "alternates"
    if alternates.is_file():
        for raw_line in alternates.read_text(encoding="utf-8", errors="replace").splitlines():
            entry = raw_line.strip()
            if not entry or entry.startswith("#"):
                continue
            alt_path = (expected_git_dir / "objects" / entry).resolve()
            if not alt_path.is_relative_to(repo_root):
                raise SandboxError(f"git alternates points outside repository root: {alt_path}")
    return expected_git_dir


def sanitize_git_history(repo_dir: Path, base_commit: str, *, hydra_image: bool = False) -> str:
    """Detach HEAD at base_commit and purge all branches, tags, reflogs, and unreachable objects.

    Prevents sub-agents from inspecting future commits or PR solutions inside prebuilt SWE images.
    Refuses linked worktrees or shared git metadata so external repos can never be mutated.
    Returns the resolved full 40-char base commit SHA.
    """
    git_dir = _assert_standalone_git_dir(repo_dir)
    full_sha = _git_checked(repo_dir, ["rev-parse", "--verify", f"{base_commit}^{{commit}}"])
    commit_sha = full_sha.decode("utf-8").strip()

    clean = ["clean", "-fdx"]
    # Hydra ships its ANTLR runtime modules as ignored files in the task image.
    if hydra_image and _git_checked(repo_dir, ["rev-parse", "HEAD"]).decode().strip() == commit_sha:
        for name in HYDRA_GENERATED:
            path = repo_dir / name
            if not path.is_file() or path.resolve() != repo_dir.resolve() / name:
                continue
            with path.open("rb") as stream:
                generated = stream.readline(256)
            if not generated.startswith(b"# Generated from ") or b" by ANTLR " not in generated:
                continue
            if _run_git(repo_dir, ["check-ignore", "-q", "--", name]).returncode == 0:
                clean.extend(["-e", "/" + name])
    _git_checked(repo_dir, ["checkout", "--detach", "--force", commit_sha])
    _git_checked(repo_dir, ["reset", "--hard", commit_sha])
    _git_checked(repo_dir, clean)

    refs_raw = _git_checked(repo_dir, ["for-each-ref", "--format=%(refname)"])
    for ref in refs_raw.decode("utf-8").splitlines():
        ref = ref.strip()
        if ref:
            _git_checked(repo_dir, ["update-ref", "-d", ref])

    for name in _TRANSIENT_GIT_REFS:
        transient = git_dir / name
        if transient.exists():
            transient.unlink()

    _git_checked(repo_dir, ["reflog", "expire", "--expire=now", "--all"])
    _git_checked(repo_dir, ["gc", "--prune=now", "--aggressive"])
    verify_clean_git_history(repo_dir, commit_sha)
    return commit_sha


def verify_clean_git_history(
    repo_dir: Path,
    base_commit: str,
    *,
    forbidden_commits: Sequence[str] = (),
) -> None:
    """Verify HEAD equals base_commit and no extra refs or forbidden commits remain reachable."""
    head = _git_checked(repo_dir, ["rev-parse", "HEAD"]).decode("utf-8").strip()
    expected = _git_checked(repo_dir, ["rev-parse", "--verify", f"{base_commit}^{{commit}}"])
    expected_sha = expected.decode("utf-8").strip()
    if head != expected_sha:
        raise SandboxError(f"HEAD mismatch after sanitation: {head} != {expected_sha}")

    remaining_refs = [
        line.strip()
        for line in _git_checked(repo_dir, ["for-each-ref", "--format=%(refname)"])
        .decode("utf-8")
        .splitlines()
        if line.strip()
    ]
    if remaining_refs:
        raise SandboxError(f"residual git refs remain after sanitation: {remaining_refs}")

    extra_commits = [
        line.strip()
        for line in _git_checked(repo_dir, ["rev-list", "--all", f"^{head}"])
        .decode("utf-8")
        .splitlines()
        if line.strip()
    ]
    if extra_commits:
        raise SandboxError(f"unreachable/future commits remain visible: {extra_commits}")

    for forbidden in forbidden_commits:
        probe = _run_git(repo_dir, ["cat-file", "-e", f"{forbidden}^{{commit}}"])
        if probe.returncode == 0:
            raise SandboxError(f"forbidden commit {forbidden!r} still exists in git object store")


def _allowed_repo_files(repo_dir: Path) -> list[str]:
    """List tracked existing files plus untracked non-ignored files, excluding Python caches."""
    out = _git_checked(
        repo_dir,
        ["ls-files", "--cached", "--others", "--exclude-standard", "-z"],
    )
    selected: set[str] = set()
    for entry in out.split(b"\x00"):
        if not entry:
            continue
        rel = entry.decode("utf-8")
        if _is_cache_path(rel):
            continue
        # A candidate edit to .gitignore must not export image-built parser modules.
        if rel in HYDRA_GENERATED and not _git_checked(repo_dir, ["ls-files", "--", rel]):
            continue
        full = repo_dir / rel
        if not full.exists() or full.is_symlink():
            continue
        info = full.lstat()
        if stat.S_ISREG(info.st_mode):
            selected.add(rel)
    return sorted(selected)


def _file_hashes(repo_dir: Path, rel_paths: Sequence[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in rel_paths:
        data = (repo_dir / rel).read_bytes()
        hashes[rel] = hashlib.sha256(data).hexdigest()
    return hashes


def _copy_repo_snapshot(src: Path, dest: Path, *, include_git: bool = False) -> None:
    """Copy a repository tree to a fresh directory without copying symlinks outside bounds."""
    dest.mkdir(parents=True, exist_ok=True)
    for root, dirs, filenames in os.walk(src):
        rel_root = Path(root).relative_to(src)
        if not include_git:
            dirs[:] = [d for d in dirs if d != ".git" and d not in _CACHE_DIR_NAMES]
        target_dir = dest / rel_root
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            if not include_git and Path(filename).suffix in _CACHE_SUFFIXES:
                continue
            source_file = Path(root) / filename
            if source_file.is_symlink():
                continue
            target_file = target_dir / filename
            shutil.copyfile(source_file, target_file)
            shutil.copymode(source_file, target_file)


def _container_state(name: str, failure: str) -> dict:
    result = _run_process(["docker", "inspect", "--format", "{{json .State}}", name], timeout=5)
    if result.returncode:
        raise SandboxError(failure or result.output)
    return json.loads(result.output)


def run_in_docker(
    command: list[str],
    repo_dir: Path,
    tmp_dir: Path | None,
    *,
    image: str,
    timeout: int = 120,
    readonly_repo: bool = True,
    memory: str = "4g",
    cpus: str = "2",
) -> CheckResult:
    """Run argv inside an offline resource-limited Docker container."""
    if not command or not command[0] or timeout <= 0:
        raise ValueError("expected a container command and a positive timeout")
    name = "copatch-swe-" + uuid.uuid4().hex
    isolation = [
        "--pull=never",
        "--network=none",
        "--log-driver=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={cpus}",
        f"--memory={memory}",
        f"--memory-swap={memory}",
    ]
    repo_source = str(repo_dir.resolve()).replace('"', '""')
    scratch = []
    if tmp_dir is not None:
        source = str(tmp_dir.resolve()).replace('"', '""')
        scratch = ["--mount", f'type=bind,"source={source}",target=/tmp']
    ro_flag = ",readonly" if readonly_repo else ""
    argv = [
        "docker",
        "run",
        "--name",
        name,
        *isolation,
        # Match the owner of the private checkout, including files created under umask 077.
        f"--user={os.getuid()}:{os.getgid()}",
        "--env=HOME=/tmp",
        "--workdir=/testbed",
        "--mount",
        f'type=bind,"source={repo_source}",target=/testbed{ro_flag}',
        *scratch,
        "--env=PYTHONDONTWRITEBYTECODE=1",
        "--env=PYTHONPATH=/testbed",
        "--env=CONDA_DEFAULT_ENV=testbed",
        (
            "--env=PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "--entrypoint",
        command[0],
        "--",
        image,
        *command[1:],
    ]
    try:
        try:
            result = _run_process(argv, timeout=timeout)
        except subprocess.TimeoutExpired:
            failure = "Docker timed out before container startup could be confirmed"
            info = _container_state(name, failure)
            started = info.get("StartedAt", "")
            if info.get("Error") or not (
                info.get("Running") or (started and not started.startswith("0001-"))
            ):
                raise SandboxError(failure) from None
            return CheckResult(124, "[container command timed out]")
        if result.returncode:
            info = _container_state(name, result.output)
            if info["Status"] != "exited" or info["Error"] or info["ExitCode"] != result.returncode:
                raise SandboxError(result.output)
        return result
    except (OSError, KeyError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        raise SandboxError("Docker could not run or inspect the container command") from exc
    finally:
        try:
            cleanup = _run_process(["docker", "rm", "--force", "--volumes", name], timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxError(f"Docker cleanup failed for {name}") from exc
        if cleanup.returncode and "no such container" not in cleanup.output.lower():
            raise SandboxError(f"Docker cleanup failed for {name}: {cleanup.output}")


def run_local_command(
    command: list[str],
    repo_dir: Path,
    tmp_dir: Path,
    timeout: int = 30,
    readonly_repo: bool = True,
) -> CheckResult:
    """Execute command against a snapshot (when readonly) or live repo for local tests."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(tmp_dir.resolve())
    env["COPATCH_TMP"] = str(tmp_dir.resolve())

    def _with_pythonpath(cwd: Path) -> dict[str, str]:
        local_env = dict(env)
        existing = local_env.get("PYTHONPATH", "")
        local_env["PYTHONPATH"] = f"{cwd}{os.pathsep}{existing}" if existing else str(cwd)
        return local_env

    if readonly_repo:
        with tempfile.TemporaryDirectory(prefix="copatch-ro-") as staging:
            snapshot = Path(staging) / "repo"
            _copy_repo_snapshot(repo_dir, snapshot, include_git=False)
            try:
                return _run_process(
                    command, cwd=snapshot, env=_with_pythonpath(snapshot), timeout=timeout
                )
            except subprocess.TimeoutExpired:
                return CheckResult(124, "[command timed out]")
    try:
        return _run_process(command, cwd=repo_dir, env=_with_pythonpath(repo_dir), timeout=timeout)
    except subprocess.TimeoutExpired:
        return CheckResult(124, "[command timed out]")


def verify_docker_image_available(image_tag: str, *, timeout: int = 15) -> None:
    """Verify Docker daemon is reachable and the target image exists locally."""
    if not image_tag or not image_tag.strip():
        raise SandboxError("Docker image tag is required for candidate execution")
    try:
        info = _run_process(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(f"Docker daemon is unavailable: {exc}") from exc
    if info.returncode != 0:
        raise SandboxError(f"Docker daemon is unavailable: {info.output.strip()}")
    try:
        inspect = _run_process(["docker", "image", "inspect", image_tag], timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(f"Could not inspect Docker image {image_tag!r}: {exc}") from exc
    if inspect.returncode != 0:
        raise SandboxError(
            f"Docker image {image_tag!r} is not available locally; pull or build it first: "
            + inspect.output.strip()
        )


def _edit_context(lines: list[str], index: int) -> str:
    start = max(0, min(index - 3, len(lines) - 8))
    end = min(start + 8, len(lines))
    while end - start > 1 and len("\n".join(lines[start:end])) > 600:
        if index - start > end - index - 1:
            start += 1
        else:
            end -= 1
    snippet = _bounded("\n".join(lines[start:end]), 600)
    return f"Source from line {start + 1}:\n```\n{snippet}\n```"


def _edit_hint(source: str, old: str) -> str:
    # Approximate locations are for display only. Edits always require an exact match.
    lines = source.splitlines()
    anchors = [re.sub(r"^\d+:\s*", "", line.strip()) for line in old.splitlines()]
    anchor = max(anchors, key=len)
    for i, line in enumerate(lines):
        if anchor and anchor in line:
            return _edit_context(lines, i)
    nearby = get_close_matches(anchor, lines, n=1, cutoff=0.65)
    if anchor and nearby:
        return _edit_context(lines, lines.index(nearby[0]))
    return "Use Grep to locate the code, then Read it."


class RepoWorkspace:
    """Isolated per-episode Git repository workspace + read-only base_commit reference."""

    def __init__(
        self,
        root: Path,
        source_repo: Path,
        base_commit: str,
        *,
        image_tag: str | None = None,
        use_docker: bool = True,
        command_runner: CommandRunner | None = None,
        sanitize: bool = True,
    ) -> None:
        if root.is_symlink():
            raise ValueError("run directory must not be a symlink")
        self.root = root.resolve()
        self.root.mkdir(mode=0o755, parents=True, exist_ok=True)
        self.repo = self.root / "repo"
        self.base_repo = self.root / "base_repo"
        self.tmp_dir = self.root / "tmp"
        self.tmp_dir.mkdir(mode=0o755, exist_ok=True)
        self.image_tag = image_tag
        self.use_docker = use_docker
        self._runner = command_runner
        self._lock = Lock()

        if not self.repo.exists():
            _assert_standalone_git_dir(source_repo)
            shutil.copytree(source_repo, self.repo, symlinks=True)
        if sanitize:
            self.base_commit = sanitize_git_history(
                self.repo, base_commit, hydra_image="facebookresearch_s_hydra-" in (image_tag or "")
            )
        else:
            _assert_standalone_git_dir(self.repo)
            full = _git_checked(self.repo, ["rev-parse", "--verify", f"{base_commit}^{{commit}}"])
            self.base_commit = full.decode("utf-8").strip()

        if not self.base_repo.exists():
            shutil.copytree(self.repo, self.base_repo, symlinks=True)

    def read_file(self, path: str, offset: int = 1, limit: int = 200) -> str:
        rel = project_path(path)
        if type(offset) is not int or type(limit) is not int or min(offset, limit) < 1:
            raise ValueError("Read offset and limit must be positive integers.")
        with self._lock:
            target = self.repo / rel
            if not target.is_file() or target.is_symlink():
                raise ValueError(f"No repository file at {path!r}. Use Glob to inspect paths.")
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[offset - 1 : offset - 1 + limit]
        text = "\n".join(f"{number}: {line}" for number, line in enumerate(sliced, offset))
        return _bounded(text)

    def _writable_path(self, path: str) -> Path:
        rel = project_path(path)
        if path in HYDRA_GENERATED and "facebookresearch_s_hydra-" in (self.image_tag or ""):
            raise ValueError("Generated Hydra parser modules are read-only.")
        return rel

    def write_file(self, path: str, content: str) -> None:
        rel = self._writable_path(path)
        if not isinstance(content, str):
            raise ValueError("Write content must be text.")
        with self._lock:
            target = self.repo / rel
            if target.exists() and (target.is_dir() or target.is_symlink()):
                raise ValueError(f"Cannot overwrite non-regular path: {path!r}")
            if target.is_file() and (
                target.stat().st_size > _MAX_OVERWRITE_BYTES
                or len(target.read_bytes().splitlines()) > _MAX_OVERWRITE_LINES
            ):
                raise ValueError(
                    f"Write cannot overwrite {path!r} (over {_MAX_OVERWRITE_LINES} lines "
                    f"or {_MAX_OVERWRITE_BYTES} bytes). Read the relevant lines and use Edit "
                    "with a short, unique old_string without Read's line numbers."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(content)
            tmp_path.replace(target)

    def edit_file(
        self, path: str, old_string: str, new_string: str, *, replace_all: bool = False
    ) -> None:
        rel = self._writable_path(path)
        if not isinstance(old_string, str) or not old_string or not isinstance(new_string, str):
            raise ValueError("Edit needs a nonempty old_string and a text new_string.")
        if not isinstance(replace_all, bool):
            raise ValueError("Edit replace_all must be a boolean.")
        with self._lock:
            target = self.repo / rel
            if not target.is_file() or target.is_symlink():
                raise ValueError(f"No repository file at {path!r}. Use Glob to inspect paths.")
            source = target.read_text(encoding="utf-8")
            first = source.find(old_string)
            if first == -1:
                raise ValueError(
                    f"Edit found no exact match in {path!r}. Copy a unique old_string with "
                    f"exact indentation and no line numbers.\n{_edit_hint(source, old_string)}"
                )
            second = source.find(old_string, first + 1)
            if not replace_all and second != -1:
                a, b = (source.count("\n", 0, pos) + 1 for pos in (first, second))
                raise ValueError(
                    f"Edit found multiple matches in {path!r} (first two at lines {a} and {b}). "
                    "Include unique surrounding text or use replace_all for every match.\n"
                    + _edit_context(source.splitlines(), a - 1)
                )
            updated = source.replace(old_string, new_string)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(updated)
            tmp_path.replace(target)

    def glob(self, pattern: str) -> list[str]:
        parts = project_path(pattern).parts
        if parts[-1] == "**":
            pattern += "/*"
        elif len(parts) == 1:
            pattern = "**/" + pattern
        with self._lock:
            allowed = set(_allowed_repo_files(self.repo))
            matches = {
                path.relative_to(self.repo).as_posix()
                for path in self.repo.glob(pattern)
                if path.is_file() and not path.is_symlink()
            }
            return sorted(allowed.intersection(matches))

    def grep(self, pattern: str, glob_pattern: str = "**/*", max_matches: int = 200) -> str:
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Grep pattern must be a nonempty regular expression string.")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from None
        selected = self.glob(glob_pattern)
        hits: list[str] = []
        with self._lock:
            for rel in selected:
                target = self.repo / rel
                try:
                    content = target.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for line_no, line in enumerate(content.splitlines(), 1):
                    if regex.search(line):
                        hits.append(f"{rel}:{line_no}:{line}")
                        if len(hits) >= max_matches:
                            hits.append("[match limit reached]")
                            return _bounded("\n".join(hits))
        return _bounded("\n".join(hits))

    def diff_stat(self) -> str:
        """Return compact diff summary relative to base_commit (including untracked files)."""
        with self._lock:
            base_files = _allowed_repo_files(self.base_repo)
            cand_files = _allowed_repo_files(self.repo)
            base_hashes = _file_hashes(self.base_repo, base_files)
            cand_hashes = _file_hashes(self.repo, cand_files)
        added = [p for p in cand_files if p not in base_hashes]
        deleted = [p for p in base_files if p not in cand_hashes]
        changed = [p for p in cand_files if p in base_hashes and cand_hashes[p] != base_hashes[p]]
        lines = []
        for path in added:
            lines.append(f"A {path}")
        for path in changed:
            lines.append(f"M {path}")
        for path in deleted:
            lines.append(f"D {path}")
        return "\n".join(lines) if lines else "(no changes)"

    def diff_preview(self, stat: str) -> str:
        """Show a short excerpt of the actual public workspace changes."""
        if not stat or stat == "(no changes)":
            return "(no changes)"
        with self._lock:
            patch = _git_checked(
                self.repo,
                ["diff", "--no-ext-diff", "--no-textconv", "--unified=2", self.base_commit],
            ).decode("utf-8", errors="replace")
        # Untracked files are absent from git diff; include their observed contents.
        if not patch:
            added = next((line[2:] for line in stat.splitlines() if line.startswith("A ")), None)
            if added:
                patch = self.read_file(added, limit=15)
        return f"{stat[:300]}\n{_bounded(patch, 1000)}".strip()

    def run_command(
        self,
        command: list[str],
        *,
        on_base: bool = False,
        readonly_repo: bool = True,
        timeout: int = 60,
        fresh_tmp: bool = False,
    ) -> CheckResult:
        """Run a candidate command inside Docker (or an explicitly injected test runner)."""
        target_repo = self.base_repo if on_base else self.repo
        if self._runner is not None:
            return self._runner(command, target_repo, self.tmp_dir, timeout, readonly_repo)
        if not self.use_docker:
            raise SandboxError(
                "Candidate commands must run inside Docker unless a test command_runner is injected"
            )
        if not self.image_tag:
            raise SandboxError("use_docker=True requires image_tag")
        return run_in_docker(
            command,
            target_repo,
            None if fresh_tmp else self.tmp_dir,
            image=self.image_tag,
            timeout=timeout,
            readonly_repo=readonly_repo,
        )


def _bounded(text: str, limit: int = _MAX_OUTPUT_BYTES) -> str:
    if len(text) > limit:
        return text[:limit] + "\n[output truncated]"
    return text


def export_and_verify_patch(
    workspace: RepoWorkspace,
    instance_id: str,
    *,
    force_patch_text: str | None = None,
) -> PatchArtifact:
    """Export full diff vs base_commit (incl. untracked/deleted) and verify real git apply.

    Strictly follows v3 Section 2.3.3:
    - Clean unchanged workspace + empty patch -> is_empty=True, apply_verified=True (model 0 code).
    - Changed workspace yet empty exported patch -> apply_verified=False (DELIVERY_FAULT).
    - Non-empty patch -> real `git apply` onto a clean base_commit copy and per-file SHA-256 check.
    """
    with workspace._lock:
        base_files = _allowed_repo_files(workspace.base_repo)
        cand_files = _allowed_repo_files(workspace.repo)
        base_hashes = _file_hashes(workspace.base_repo, base_files)
        cand_hashes = _file_hashes(workspace.repo, cand_files)

        added = tuple(p for p in cand_files if p not in base_hashes)
        deleted = tuple(p for p in base_files if p not in cand_hashes)
        changed = tuple(
            p for p in cand_files if p in base_hashes and cand_hashes[p] != base_hashes[p]
        )

        if force_patch_text is not None:
            patch_text = force_patch_text
        else:
            with tempfile.TemporaryDirectory(prefix=".export-idx-", dir=workspace.root) as tmp:
                tmp_index = str(Path(tmp) / "index")
                env = {"GIT_INDEX_FILE": tmp_index}
                _git_checked(workspace.repo, ["read-tree", workspace.base_commit], env=env)
                to_stage = [*added, *changed]
                if to_stage:
                    _git_checked(workspace.repo, ["add", "--force", "--", *to_stage], env=env)
                if deleted:
                    _git_checked(
                        workspace.repo,
                        ["rm", "--cached", "--ignore-unmatch", "--", *deleted],
                        env=env,
                    )
                raw = _git_checked(
                    workspace.repo,
                    ["diff", "--cached", "--binary", "--full-index", workspace.base_commit],
                    env=env,
                )
                patch_text = raw.decode("utf-8", errors="surrogateescape")

    patch_sha256 = hashlib.sha256(patch_text.encode("utf-8", errors="surrogateescape")).hexdigest()
    has_changes = bool(added or changed or deleted)

    if not has_changes and patch_text == "":
        return PatchArtifact(
            instance_id=instance_id,
            base_commit=workspace.base_commit,
            patch_text="",
            patch_sha256=patch_sha256,
            is_empty=True,
            added_files=(),
            changed_files=(),
            deleted_files=(),
            file_sha256=cand_hashes,
            apply_verified=True,
            verification_error=None,
            image_tag=workspace.image_tag,
        )

    if has_changes and patch_text == "":
        return PatchArtifact(
            instance_id=instance_id,
            base_commit=workspace.base_commit,
            patch_text="",
            patch_sha256=patch_sha256,
            is_empty=True,
            added_files=added,
            changed_files=changed,
            deleted_files=deleted,
            file_sha256=cand_hashes,
            apply_verified=False,
            verification_error="candidate workspace has changes but exported patch is empty",
            image_tag=workspace.image_tag,
        )

    # Non-empty patch: apply onto a clean base_commit copy and verify full file list + SHA-256.
    with tempfile.TemporaryDirectory(prefix=".verify-apply-", dir=workspace.root) as tmp:
        verify_repo = Path(tmp) / "clean"
        shutil.copytree(workspace.base_repo, verify_repo, symlinks=True)
        patch_file = Path(tmp) / "candidate.patch"
        patch_file.write_bytes(patch_text.encode("utf-8", errors="surrogateescape"))

        applied = _run_git(
            verify_repo,
            ["apply", "--whitespace=nowarn", str(patch_file)],
            timeout=60,
        )
        if applied.returncode != 0:
            err = applied.stderr.decode("utf-8", errors="replace").strip()
            return PatchArtifact(
                instance_id=instance_id,
                base_commit=workspace.base_commit,
                patch_text=patch_text,
                patch_sha256=patch_sha256,
                is_empty=False,
                added_files=added,
                changed_files=changed,
                deleted_files=deleted,
                file_sha256=cand_hashes,
                apply_verified=False,
                verification_error=f"git apply failed on clean base_commit: {err}",
                image_tag=workspace.image_tag,
            )

        applied_files = _allowed_repo_files(verify_repo)
        applied_hashes = _file_hashes(verify_repo, applied_files)

    if applied_hashes != cand_hashes:
        return PatchArtifact(
            instance_id=instance_id,
            base_commit=workspace.base_commit,
            patch_text=patch_text,
            patch_sha256=patch_sha256,
            is_empty=False,
            added_files=added,
            changed_files=changed,
            deleted_files=deleted,
            file_sha256=cand_hashes,
            apply_verified=False,
            verification_error="applied clean checkout file hashes differ from candidate workspace",
            image_tag=workspace.image_tag,
        )

    return PatchArtifact(
        instance_id=instance_id,
        base_commit=workspace.base_commit,
        patch_text=patch_text,
        patch_sha256=patch_sha256,
        is_empty=False,
        added_files=added,
        changed_files=changed,
        deleted_files=deleted,
        file_sha256=cand_hashes,
        apply_verified=True,
        verification_error=None,
        image_tag=workspace.image_tag,
    )


def validate_regression_targets(
    workspace: RepoWorkspace,
    targets: Sequence[str],
) -> list[str]:
    """Validate tester-chosen repository test targets (paths or path::nodeid)."""
    valid: list[str] = []
    for raw in targets:
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("-"):
            continue
        file_part, sep, node_part = cleaned.partition("::")
        try:
            rel = project_path(file_part)
        except ValueError:
            continue
        if any(
            not p.exists() or p.is_symlink()
            for p in (workspace.base_repo / rel, workspace.repo / rel)
        ):
            continue
        normalized = f"{rel.as_posix()}{sep}{node_part}" if sep else rel.as_posix()
        if normalized not in valid:
            valid.append(normalized)
    return valid


def _has_existing_pass(workspace: RepoWorkspace, output: str, py: str, timeout: int) -> bool:
    """Check that at least one passed pytest node was present before the patch."""
    passed = {line[7:].strip() for line in output.splitlines() if line.startswith("PASSED ")}
    files = validate_regression_targets(
        workspace, sorted({node.split("::", 1)[0] for node in passed})
    )
    changed = []
    for name in files:
        baseline = workspace.base_repo / name
        if baseline.is_file():
            if baseline.read_bytes() == (workspace.repo / name).read_bytes():
                return True
            changed.append(name)
    if not changed:
        return False
    # An edited module may contain both old and new tests. Ask pytest for its original IDs.
    collected = workspace.run_command(
        [py, "-m", "pytest", "--collect-only", "-q", "--color=no", *changed],
        on_base=True,
        timeout=timeout,
        fresh_tmp=True,
    )
    return collected.returncode == 0 and not passed.isdisjoint(collected.output.splitlines())


def parse_pytest_counts(output: str) -> tuple[int, int, int]:
    """Extract (passed, failed, errors) counts from pytest output (summary + -rA lines)."""
    passed = 0
    failed = 0
    errors = 0
    for match in re.finditer(r"(\d+)\s+passed\b", output):
        passed = max(passed, int(match.group(1)))
    for match in re.finditer(r"(\d+)\s+failed\b", output):
        failed = max(failed, int(match.group(1)))
    for match in re.finditer(r"(\d+)\s+errors?\b", output):
        errors = max(errors, int(match.group(1)))

    # Also inspect pytest -rA / verbose test status lines as a cross-check.
    line_passed = 0
    line_failed = 0
    line_errors = 0
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("PASSED "):
            line_passed += 1
        elif line.startswith("FAILED "):
            line_failed += 1
        elif line.startswith("ERROR "):
            line_errors += 1
    return max(passed, line_passed), max(failed, line_failed), max(errors, line_errors)


def run_tester_verification(
    workspace: RepoWorkspace,
    *,
    repro_script: str,
    regression_targets: Sequence[str] | None = None,
    regression_cmd: list[str] | None = None,
    python_executable: str | None = None,
    timeout: int = 60,
) -> TesterReport:
    """Execute Tester's 3-step anti-false-green protocol (v3 Section 3.2).

    1. Fail-on-Base: repro script MUST fail on clean base_commit.
    2. Pass-on-Candidate: same repro script MUST pass on candidate snapshot.
    3. Existing regression pytest: Harness invokes trusted pytest over validated repo
       targets (or host default command) and requires >= 1 actually collected & passed test.
    """
    if not isinstance(repro_script, str) or not repro_script.strip():
        return TesterReport(
            status=TesterStatus.NOT_RUN,
            summary="Tester did not provide a nonempty reproduction script.",
        )

    py = python_executable or ("python" if workspace.use_docker else sys.executable)
    # Pass the public script directly. Each Docker check gets its own writable /tmp.
    repro_cmd = [py, "-B", "-c", repro_script]

    # Step 1: Fail-on-Base (read-only clean base_commit)
    base_res = workspace.run_command(
        repro_cmd, on_base=True, readonly_repo=True, timeout=timeout, fresh_tmp=True
    )
    if base_res.returncode == 124:
        return TesterReport(
            status=TesterStatus.TIMEOUT,
            summary="Repro script timed out on base_commit.",
            base_result=base_res,
        )
    if base_res.returncode == 0:
        return TesterReport(
            status=TesterStatus.REPRO_DID_NOT_FAIL_ON_BASE,
            summary=(
                "Invalid repro script: exited 0 on unpatched base_commit.\n"
                + _bounded(base_res.output, 2000)
            ),
            base_result=base_res,
        )

    # Step 2: Pass-on-Candidate (read-only candidate snapshot)
    cand_res = workspace.run_command(
        repro_cmd, on_base=False, readonly_repo=True, timeout=timeout, fresh_tmp=True
    )
    if cand_res.returncode == 124:
        return TesterReport(
            status=TesterStatus.TIMEOUT,
            summary="Repro script timed out on candidate workspace.",
            base_result=base_res,
            candidate_result=cand_res,
        )
    if cand_res.returncode != 0:
        return TesterReport(
            status=TesterStatus.REPRO_FAILED_ON_CANDIDATE,
            summary=(
                f"Repro failed on candidate (exit {cand_res.returncode}).\n"
                + _bounded(cand_res.output, 4000)
            ),
            base_result=base_res,
            candidate_result=cand_res,
        )

    # Step 3: Existing regression tests via trusted pytest entry + real pass-count verification
    if regression_targets is not None:
        validated = validate_regression_targets(workspace, regression_targets)
        if not validated:
            return TesterReport(
                status=TesterStatus.NO_TESTS_COLLECTED,
                summary="Tester provided no valid existing repository regression targets.",
                base_result=base_res,
                candidate_result=cand_res,
            )
        reg_cmd = [py, "-m", "pytest", "-rA", "--color=no", "--tb=short", *validated]
    elif regression_cmd is not None:
        reg_cmd = list(regression_cmd)
        if any(Path(arg).name == "pytest" for arg in reg_cmd):
            reg_cmd.extend(["-rA", "--color=no"])
    else:
        reg_cmd = [py, "-m", "pytest", "-rA", "--color=no", "--tb=short"]

    reg_res = workspace.run_command(
        reg_cmd, on_base=False, readonly_repo=True, timeout=timeout, fresh_tmp=True
    )
    if reg_res.returncode == 124:
        return TesterReport(
            status=TesterStatus.TIMEOUT,
            summary="Regression test command timed out.",
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )
    passed_count, failed_count, error_count = parse_pytest_counts(reg_res.output)
    if reg_res.returncode == 5 or (
        reg_res.returncode == 0
        and not failed_count
        and not error_count
        and (not passed_count or not _has_existing_pass(workspace, reg_res.output, py, timeout))
    ):
        return TesterReport(
            status=TesterStatus.NO_TESTS_COLLECTED,
            summary=(
                "No passing baseline regression test was identified "
                f"(exit {reg_res.returncode}, total passed={passed_count}).\n"
                + _bounded(reg_res.output, 2000)
            ),
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )
    if reg_res.returncode != 0 or failed_count > 0 or error_count > 0:
        return TesterReport(
            status=TesterStatus.REGRESSION_FAILED,
            summary=(
                f"Repro passed, but existing regression tests failed "
                f"(exit {reg_res.returncode}, passed={passed_count}, "
                f"failed={failed_count}, errors={error_count}).\n" + _bounded(reg_res.output, 4000)
            ),
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )

    return TesterReport(
        status=TesterStatus.REPRO_VERIFIED_PASS,
        summary=(
            "True green light: repro failed on base_commit, passed on candidate, "
            f"and regressions passed ({passed_count} passed, including a baseline test).\n"
            + _bounded(reg_res.output, 2000)
        ),
        base_result=base_res,
        candidate_result=cand_res,
        regression_result=reg_res,
    )


def dir_size_bytes(path: Path) -> int:
    """Compute total regular-file bytes inside a directory tree (0 if absent)."""
    if not path.exists():
        return 0
    total = 0
    for root, _, filenames in os.walk(path):
        for filename in filenames:
            target = Path(root) / filename
            try:
                if not target.is_symlink():
                    total += target.stat().st_size
            except OSError:
                continue
    return total


def reclaim_workspace_trees(workspace: RepoWorkspace) -> dict[str, int]:
    """Delete rebuildable repo/base_repo/tmp trees while preserving logs, patch, and receipts."""
    before = dir_size_bytes(workspace.root)
    for target in (workspace.repo, workspace.base_repo, workspace.tmp_dir):
        if target.exists():
            shutil.rmtree(target, ignore_errors=False)
    after = dir_size_bytes(workspace.root)
    return {
        "before_bytes": before,
        "after_bytes": after,
        "reclaimed_bytes": max(0, before - after),
    }


def extract_repo_from_docker_image(
    image_tag: str,
    dest_dir: Path,
    *,
    container_repo_path: str = "/testbed",
    pull_if_missing: bool = False,
    timeout: int = 180,
) -> Path:
    """Extract /testbed from a prebuilt SWE Docker image into a reusable host cache directory."""
    dest_dir = dest_dir.expanduser().resolve()
    if (dest_dir / ".git").exists():
        return dest_dir

    if pull_if_missing:
        inspect = _run_process(["docker", "image", "inspect", image_tag], timeout=15)
        if inspect.returncode != 0:
            pulled = _run_process(["docker", "pull", image_tag], timeout=max(timeout, 600))
            if pulled.returncode != 0:
                raise SandboxError(f"docker pull {image_tag} failed: {pulled.output}")

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    name = "copatch-extract-" + uuid.uuid4().hex[:12]
    staging = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}-", dir=dest_dir.parent))
    extracted = staging / "repo"
    try:
        created = _run_process(["docker", "create", "--name", name, image_tag], timeout=30)
        if created.returncode != 0:
            raise SandboxError(f"docker create {image_tag} failed: {created.output}")
        copied = _run_process(
            ["docker", "cp", f"{name}:{container_repo_path}", str(extracted)],
            timeout=timeout,
        )
        if copied.returncode != 0 or not (extracted / ".git").exists():
            raise SandboxError(f"docker cp {name}:{container_repo_path} failed: {copied.output}")
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        extracted.replace(dest_dir)
        return dest_dir
    finally:
        _run_process(["docker", "rm", "--force", name], timeout=10)
        shutil.rmtree(staging, ignore_errors=True)
