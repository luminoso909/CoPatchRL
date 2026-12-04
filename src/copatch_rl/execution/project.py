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
from pathlib import Path, PureWindowsPath
from threading import Lock

from copatch_rl.contracts import PatchArtifact, TesterStatus

_CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_CACHE_SUFFIXES = frozenset({".pyc", ".pyo"})
_TRANSIENT_GIT_REFS = ("FETCH_HEAD", "ORIG_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD")
_MAX_OUTPUT_BYTES = 16_384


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


def sanitize_git_history(repo_dir: Path, base_commit: str) -> str:
    """Detach HEAD at base_commit and purge all branches, tags, reflogs, and unreachable objects.

    Prevents sub-agents from inspecting future commits or PR solutions inside prebuilt SWE images.
    Returns the resolved full 40-char base commit SHA.
    """
    if not (repo_dir / ".git").exists():
        raise SandboxError(f"not a git repository: {repo_dir}")
    full_sha = _git_checked(repo_dir, ["rev-parse", "--verify", f"{base_commit}^{{commit}}"])
    commit_sha = full_sha.decode("utf-8").strip()

    _git_checked(repo_dir, ["checkout", "--detach", "--force", commit_sha])
    _git_checked(repo_dir, ["reset", "--hard", commit_sha])
    _git_checked(repo_dir, ["clean", "-fdx"])

    refs_raw = _git_checked(repo_dir, ["for-each-ref", "--format=%(refname)"])
    for ref in refs_raw.decode("utf-8").splitlines():
        ref = ref.strip()
        if ref:
            _git_checked(repo_dir, ["update-ref", "-d", ref])

    git_dir_raw = _git_checked(repo_dir, ["rev-parse", "--git-dir"]).decode("utf-8").strip()
    git_dir = (repo_dir / git_dir_raw).resolve()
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
    tmp_dir: Path,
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
    tmp_source = str(tmp_dir.resolve()).replace('"', '""')
    ro_flag = ",readonly" if readonly_repo else ""
    argv = [
        "docker",
        "run",
        "--name",
        name,
        *isolation,
        "--workdir=/testbed",
        "--mount",
        f'type=bind,"source={repo_source}",target=/testbed{ro_flag}',
        "--mount",
        f'type=bind,"source={tmp_source}",target=/tmp',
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


class RepoWorkspace:
    """Isolated per-episode Git repository workspace + read-only base_commit reference."""

    def __init__(
        self,
        root: Path,
        source_repo: Path,
        base_commit: str,
        *,
        image_tag: str | None = None,
        use_docker: bool = False,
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
            shutil.copytree(source_repo, self.repo, symlinks=True)
        if sanitize:
            self.base_commit = sanitize_git_history(self.repo, base_commit)
        else:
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

    def write_file(self, path: str, content: str) -> None:
        rel = project_path(path)
        if not isinstance(content, str):
            raise ValueError("Write content must be text.")
        with self._lock:
            target = self.repo / rel
            if target.exists() and (target.is_dir() or target.is_symlink()):
                raise ValueError(f"Cannot overwrite non-regular path: {path!r}")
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
        rel = project_path(path)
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
                raise ValueError(f"Edit found no matching text in {path!r}. Read the file first.")
            if not replace_all and source.find(old_string, first + 1) != -1:
                raise ValueError(
                    "Edit found multiple matches. Include more context or set replace_all."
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

    def run_command(
        self,
        command: list[str],
        *,
        on_base: bool = False,
        readonly_repo: bool = True,
        timeout: int = 60,
    ) -> CheckResult:
        """Run a command inside Docker or the configured local runner."""
        target_repo = self.base_repo if on_base else self.repo
        if self._runner is not None:
            return self._runner(command, target_repo, self.tmp_dir, timeout, readonly_repo)
        if self.use_docker:
            if not self.image_tag:
                raise SandboxError("use_docker=True requires image_tag")
            return run_in_docker(
                command,
                target_repo,
                self.tmp_dir,
                image=self.image_tag,
                timeout=timeout,
                readonly_repo=readonly_repo,
            )
        return run_local_command(
            command, target_repo, self.tmp_dir, timeout=timeout, readonly_repo=readonly_repo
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


def run_tester_verification(
    workspace: RepoWorkspace,
    *,
    repro_script: str,
    regression_cmd: list[str] | None = None,
    python_executable: str | None = None,
    timeout: int = 60,
) -> TesterReport:
    """Execute Tester's 3-step anti-false-green protocol (v3 Section 3.2).

    1. Fail-on-Base: repro script MUST fail on clean base_commit.
    2. Pass-on-Candidate: same repro script MUST pass on candidate snapshot.
    3. Existing regression pytest: MUST collect and pass tests (no regression_failed).
    """
    if not isinstance(repro_script, str) or not repro_script.strip():
        return TesterReport(
            status=TesterStatus.REPRO_DID_NOT_FAIL_ON_BASE,
            summary="Tester did not provide a nonempty reproduction script.",
        )

    py = python_executable or ("python" if workspace.use_docker else sys.executable)
    script_name = f"repro_{uuid.uuid4().hex[:8]}.py"
    host_script = workspace.tmp_dir / script_name
    host_script.write_text(repro_script, encoding="utf-8")
    script_arg = f"/tmp/{script_name}" if workspace.use_docker else str(host_script)
    repro_cmd = [py, "-B", script_arg]

    # Step 1: Fail-on-Base (read-only clean base_commit)
    base_res = workspace.run_command(repro_cmd, on_base=True, readonly_repo=True, timeout=timeout)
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
    cand_res = workspace.run_command(repro_cmd, on_base=False, readonly_repo=True, timeout=timeout)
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

    # Step 3: Existing regression tests on read-only candidate snapshot
    reg_cmd = regression_cmd if regression_cmd is not None else [py, "-m", "pytest", "-q"]
    reg_res = workspace.run_command(reg_cmd, on_base=False, readonly_repo=True, timeout=timeout)
    if reg_res.returncode == 124:
        return TesterReport(
            status=TesterStatus.TIMEOUT,
            summary="Regression test command timed out.",
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )
    if reg_res.returncode == 5:
        return TesterReport(
            status=TesterStatus.NO_TESTS_COLLECTED,
            summary="Regression command collected no tests (pytest exit 5).",
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )
    if reg_res.returncode != 0:
        return TesterReport(
            status=TesterStatus.REGRESSION_FAILED,
            summary=(
                f"Repro passed, but existing regression tests failed (exit {reg_res.returncode}).\n"
                + _bounded(reg_res.output, 4000)
            ),
            base_result=base_res,
            candidate_result=cand_res,
            regression_result=reg_res,
        )

    return TesterReport(
        status=TesterStatus.REPRO_VERIFIED_PASS,
        summary=(
            "True green light: repro failed on base_commit, passed on candidate, "
            "and existing regression tests passed.\n" + _bounded(reg_res.output, 2000)
        ),
        base_result=base_res,
        candidate_result=cand_res,
        regression_result=reg_res,
    )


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
