"""Dell-side Docker image rotation for the fixed Train schedule."""

import os
import shutil
import subprocess
import time
from pathlib import Path

_GIB = 1 << 30
_DOCKER = Path("/var/lib/docker")


def check_d_space() -> int:
    """Return free bytes on Windows D. Leave 1 GiB beyond the 20 GiB floor."""
    free = shutil.disk_usage("/mnt/d").free
    if free < 21 * _GIB:
        raise OSError(f"Windows D: {free / _GIB:.2f} GiB free; stop before the 20 GiB floor")
    return free


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=120, check=check
    )


def _make_room(tags: list[str], index: int, needed: int, evicted: list[str]) -> None:
    """Measure actual free bytes after each removal because images share layers."""

    def free():
        return shutil.disk_usage(_DOCKER).free

    if free() >= needed:
        return
    installed = _docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}").stdout.splitlines()
    candidates = set(installed).intersection(tags) - {tags[index]}
    next_use = {tag: i for i, tag in reversed(list(enumerate(tags[index + 1 :])))}
    for tag in sorted(candidates, key=lambda t: (next_use.get(t, len(tags)), t), reverse=True):
        # Without --force Docker refuses removal of an image required by an existing container.
        if _docker("image", "rm", "--no-prune", tag, check=False).returncode == 0:
            evicted.append(tag)
            if free() >= needed:
                return
    raise OSError(f"Docker has {free() / _GIB:.2f} GiB free; need {needed / _GIB:g} GiB")


def _pull(tag: str) -> tuple[int, str]:
    deadline = time.monotonic() + 900
    with subprocess.Popen(
        ["docker", "pull", "--quiet", tag],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        try:
            while True:
                check_d_space()
                try:
                    output, _ = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Docker pull timed out for {tag}") from None
                else:
                    return proc.returncode, output
        finally:
            if proc.poll() is None:
                proc.kill()


def ensure_train_image(tags: list[str], index: int) -> dict:
    """Ensure this group's image exists, also on a repo-cache hit or a second epoch."""
    tag = tags[index]
    started = time.monotonic()
    evicted: list[str] = []
    check_d_space()
    if not os.path.ismount(_DOCKER) or _docker(
        "info", "--format", "{{.DockerRootDir}}"
    ).stdout.strip() != str(_DOCKER):
        raise OSError("Expected Dell Docker to use the dedicated /var/lib/docker mount")
    inspect = ("image", "inspect", "--format", "{{.Id}}", tag)
    result = _docker(*inspect, check=False)
    pulled = result.returncode != 0
    if pulled:
        needed = 5 * _GIB
        for attempt in range(3):
            _make_room(tags, index, needed, evicted)
            check_d_space()
            code, output = _pull(tag)
            if code == 0:
                break
            if attempt == 2:
                raise RuntimeError(f"Docker pull failed for {tag}: {output[-500:]}")
            if "no space left" in output.lower():
                needed = max(needed + _GIB, shutil.disk_usage(_DOCKER).free + _GIB)
            time.sleep(3 * (attempt + 1))
        result = _docker(*inspect)
    _make_room(tags, index, 2 * _GIB, evicted)
    return {
        "image": tag,
        "image_id": result.stdout.strip(),
        "pulled": pulled,
        "evicted": evicted,
        "elapsed_s": time.monotonic() - started,
        "docker_free_bytes": shutil.disk_usage(_DOCKER).free,
        "d_free_bytes": check_d_space(),
    }
