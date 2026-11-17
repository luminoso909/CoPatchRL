#!/usr/bin/env python3
"""Bounded Stage 1 asset preflight. Run with the project's installed Python environment.

Nothing runs on import. Explicit phases fetch assets, build a custom image, and verify
them. Candidate and reference imports/calls happen only through Docker. Public
upstream test semantics are reconstructed by a host oracle; these are NOT unseen
private tests or a complete benchmark evaluation.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import tomllib
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from copatch_rl.data.ingest import ingest
from copatch_rl.data.validate import Assets, validate
from copatch_rl.execution.grader import Case, Frozen, Grader, Task, load_task
from copatch_rl.execution.repository_tests import RepositorySuite
from copatch_rl.execution.sandbox import Limits
from copatch_rl.execution.workspace import Snapshot, _hash, save_snapshot

MBPP_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
SWE_REV = "77cab9055d42ab4a5c25c89a8f937096db13558e"
INSTANCE = "sqlfluff__sqlfluff.50a1c4b6.combine_file__19akfyic"
MIRROR = "swesmith/sqlfluff__sqlfluff.50a1c4b6"
UPSTREAM_COMMIT = "50a1c4b6ff171188b6b70b39afe82a707b4919ac"
COMMITS = {
    "clean": "aeeb06ca3b23578861bd744ff600b2c8eb3c1159",
    "bug": "eb76d381ef7cf2668ec5a0614f32ec8614656ed7",
    "test_removed": "aef0e06e8446b621fbfc529d5803fd5c76496ef8",
}
MODULE = "src/sqlfluff/cli/helpers.py"
TEST_FILE = "test/cli/helpers_test.py"
SOURCE_HASHES = {
    "clean": "4ee1dfaea15304b0903e2498f82aa118a9231514f11f43957d86877d23f03d5d",
    "bug": "bbdedf0b9072c662b90cdc141a559fd93c23fdb9cd432c09ae1e3335f11d8c42",
    "test": "5adab81ccbca9201337069f911235d634934a081804ceb58acd6bc7836640b26",
}
TEST_PREFIX = "test/cli/helpers_test.py::"
# Only public node identities and observation operations are committed. Inputs and
# expected values are extracted from the SHA256-pinned official test file at runtime.
NODE_MAP = (
    ("f2p", "test__cli__helpers__wrap_field_a", "wrap_field"),
    ("f2p", "test__cli__helpers__wrap_field_b", "wrap_field"),
    ("f2p", "test__cli__helpers__wrap_field_c", "wrap_field"),
    ("f2p", "test_cli__helpers__lazy_sequence", "lazy_sequence"),
    ("p2p", "test__cli__helpers__wrap_elem[abc-5-res0]", "wrap_elem"),
    ("p2p", "test__cli__helpers__pad_line", "pad_line"),
)

# No expected values, upstream node IDs, reference implementation or case inventory.
# Import the real candidate package, without modifying sys.path or replacing modules
# with stubs. Distribution metadata and dependencies are supplied by the locked image.
WRAPPER = textwrap.dedent("""\
    import importlib
    import importlib.util
    import sys
    from pathlib import Path

    def _helpers():
        root = Path(__file__).parent / "src" / "sqlfluff"
        spec = importlib.util.spec_from_file_location(
            "sqlfluff", root / "__init__.py", submodule_search_locations=[str(root)]
        )
        if spec is None or spec.loader is None:
            raise ImportError("candidate package unavailable")
        package = importlib.util.module_from_spec(spec)
        sys.modules["sqlfluff"] = package
        spec.loader.exec_module(package)
        return importlib.import_module("sqlfluff.cli.helpers")

    def observe(operation, arguments):
        helpers = _helpers()
        if operation == "wrap_field":
            label, value, width, fields = arguments
            result = helpers.wrap_field(label, value, width)
            return [
                key.split(":", 1)[1] in result
                if key.startswith("$contains:") else result[key]
                for key in fields
            ]
        if operation == "wrap_elem":
            return helpers.wrap_elem(*arguments)
        if operation == "pad_line":
            return [helpers.pad_line(*call) for call in arguments[0]]
        if operation == "lazy_sequence":
            values, index = arguments
            getter_called = False
            def getter():
                nonlocal getter_called
                getter_called = True
                return values
            sequence = helpers.LazySequence(getter)
            before = getter_called
            item = sequence[index]
            after = getter_called
            return {
                "getter_called_before_access": before,
                "item": item,
                "getter_called_after_access": after,
                "length": len(sequence),
            }
        raise ValueError("unknown host observation operation")
""").encode()
WRAPPER_PATH = "copatch_observe_helpers.py"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_cases(test_bytes: bytes) -> tuple:
    """Six explicit AST mappings; never import/evaluate the official test module."""
    if sha(test_bytes) != SOURCE_HASHES["test"]:
        raise ValueError("oracle extraction requires the fixed official test SHA256")
    functions = {
        node.name: node for node in ast.parse(test_bytes).body if isinstance(node, ast.FunctionDef)
    }
    cases = []
    for partition, name, operation in NODE_MAP:
        node = functions[name.split("[")[0]]
        checks = [n.test for n in node.body if isinstance(n, ast.Assert)]
        if operation == "wrap_field":
            call = next(n.value for n in node.body if isinstance(n, ast.Assign))
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                raise ValueError("unexpected wrap_field call")
            if call.func.id != "wrap_field" or len(call.args) != 2:
                raise ValueError("unexpected wrap_field signature")
            keywords = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            if set(keywords) != {"width"}:
                raise ValueError("unexpected wrap_field keywords")
            args = [ast.literal_eval(a) for a in call.args] + [keywords["width"]]
            fields, expected = [], []
            for check in checks:
                if not isinstance(check, ast.Compare) or len(check.ops) != 1:
                    raise ValueError("unsupported wrap_field assertion")
                if isinstance(check.ops[0], ast.In):
                    if not isinstance(check.comparators[0], ast.Name):
                        raise ValueError("unsupported membership assertion")
                    fields.append("$contains:" + ast.literal_eval(check.left))
                    expected.append(True)
                elif isinstance(check.ops[0], ast.Eq) and isinstance(check.left, ast.Subscript):
                    fields.append(ast.literal_eval(check.left.slice))
                    expected.append(ast.literal_eval(check.comparators[0]))
                else:
                    raise ValueError("unsupported field assertion")
            args.append(fields)
        elif operation == "wrap_elem":
            decorator = node.decorator_list[0]
            if not isinstance(decorator, ast.Call):
                raise ValueError("unexpected parametrization")
            if ast.literal_eval(decorator.args[0]) != "in_str,length,res":
                raise ValueError("unexpected wrap_elem parameter names")
            # The pinned dataset declares precisely parameter index 0 (res0).
            parameter = ast.literal_eval(decorator.args[1])[0]
            args, expected = list(parameter[:2]), parameter[2]
        elif operation == "pad_line":
            calls, expected = [], []
            for check in checks:
                if (
                    not isinstance(check, ast.Compare)
                    or len(check.ops) != 1
                    or not isinstance(check.ops[0], ast.Eq)
                    or not isinstance(check.left, ast.Call)
                ):
                    raise ValueError("unsupported pad_line assertion")
                call = check.left
                values = [ast.literal_eval(value) for value in call.args]
                if call.keywords:
                    if len(call.keywords) != 1 or call.keywords[0].arg != "align":
                        raise ValueError("unexpected padding keyword")
                    values.append(ast.literal_eval(call.keywords[0].value))
                calls.append(values)
                expected.append(ast.literal_eval(check.comparators[0]))
            args = [calls]
        elif operation == "lazy_sequence":
            getter = next(n for n in node.body if isinstance(n, ast.FunctionDef))
            values = ast.literal_eval(
                next(n.value for n in getter.body if isinstance(n, ast.Return))
            )
            if (
                len(checks) != 4
                or not isinstance(checks[0], ast.UnaryOp)
                or not isinstance(checks[0].op, ast.Not)
                or not isinstance(checks[1], ast.Compare)
                or not isinstance(checks[1].left, ast.Subscript)
                or not isinstance(checks[2], ast.Name)
                or not isinstance(checks[3], ast.Compare)
            ):
                raise ValueError("unexpected lazy-sequence assertions")
            args = [values, ast.literal_eval(checks[1].left.slice)]
            expected = {
                "getter_called_before_access": False,
                "item": ast.literal_eval(checks[1].comparators[0]),
                "getter_called_after_access": True,
                "length": ast.literal_eval(checks[3].comparators[0]),
            }
        else:
            raise ValueError("unmapped official test")
        cases.append((partition, name, operation, args, expected, len(checks)))
    if len(cases) != 6 or sum(case[5] for case in cases) != 19:
        raise ValueError("incomplete source assertion coverage")
    return tuple(cases)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    path.chmod(0o600)


def run(command: list[str], *, cwd: Path | None = None, timeout: int = 120) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command[0]}\n"
            + result.stderr[-8000:]
            + result.stdout[-8000:]
        )
    return result.stdout


def download(url: str, path: Path, *, revision: str | None = None) -> bytes:
    """Save response bytes and a resumable hash lock; enforce HF response revision."""
    receipt = path.with_name(path.name + ".provenance.json")
    headers = path.with_name(path.name + ".headers")
    if path.exists():
        old = json.loads(receipt.read_bytes())
        data = path.read_bytes()
        if old["url"] != url or old["sha256"] != sha(data) or old["revision"] != revision:
            raise ValueError("existing asset provenance mismatch: " + str(path))
        return data
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--max-time",
            "180",
            "--max-filesize",
            str(200 * 1024 * 1024),
            "--dump-header",
            str(headers),
            "--output",
            str(temporary),
            url,
        ],
        timeout=190,
    )
    if revision is not None:
        revisions = re.findall(r"^x-revision:\s*(\S+)", headers.read_text(), re.M | re.I)
        if not revisions or revisions[-1] != revision:
            raise ValueError("HF x-revision mismatch: " + url)
    data = temporary.read_bytes()
    temporary.replace(path)
    path.chmod(0o600)
    write_json(
        receipt,
        {
            "url": url,
            "revision": revision,
            "sha256": sha(data),
            "bytes": len(data),
            "fetched_at": datetime.now(UTC).isoformat(),
        },
    )
    return data


def row(
    root: Path, name: str, dataset: str, config: str, split: str, offset: int, revision: str
) -> dict:
    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
        f"&config={config}&split={split}&offset={offset}&length=1"
    )
    response = json.loads(download(url, root / "raw" / f"{name}.json", revision=revision))
    if len(response["rows"]) != 1:
        raise ValueError("expected exactly one official record")
    record = response["rows"][0]
    if record["row_idx"] != offset or record.get("truncated_cells"):
        raise ValueError("wrong offset or truncated official record")
    return record["row"]


def tree_hashes(directory: Path) -> dict[str, str]:
    return {
        p.relative_to(directory).as_posix(): sha(p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != ".archive-sha256"
    }


def extract(archive: Path, target: Path) -> None:
    checksum = sha(archive.read_bytes())
    if target.exists():
        if (target / ".archive-sha256").read_text() != checksum:
            raise ValueError("existing extraction has a different archive")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="extract-", dir=target.parent) as temporary:
        stage = Path(temporary) / "tree"
        stage.mkdir()
        seen: set[str] = set()
        total = 0
        with tarfile.open(archive, "r:gz") as handle:
            for member in handle:
                parts = PurePosixPath(member.name).parts
                if member.name.startswith("/") or any(p in {"..", ".git"} for p in parts):
                    raise ValueError("unsafe archive name")
                if len(parts) < 2:
                    if not member.isdir():
                        raise ValueError("unexpected archive root")
                    continue
                relative = PurePosixPath(*parts[1:]).as_posix()
                destination = stage / relative
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile() or relative in seen or member.size > 32 * 1024 * 1024:
                    raise ValueError("unsupported link, duplicate or oversized archive member")
                seen.add(relative)
                total += member.size
                if total > 512 * 1024 * 1024:
                    raise ValueError("archive exceeds controlled sample limit")
                source = handle.extractfile(member)
                if source is None:
                    raise ValueError("unreadable archive member")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read())
        (stage / ".archive-sha256").write_text(checksum)
        stage.rename(target)


def fetch(root: Path) -> None:
    mbpp = row(root, "mbpp-602", "google-research-datasets/mbpp", "full", "train", 1, MBPP_REV)
    swe = row(
        root, "swesmith-row45500", "SWE-bench/SWE-smith-py", "default", "train", 45500, SWE_REV
    )
    if mbpp["task_id"] != 602 or swe["instance_id"] != INSTANCE:
        raise ValueError("pinned row identity mismatch; do not select a replacement task")
    if mbpp["test_setup_code"] or not isinstance(mbpp["code"], str):
        raise ValueError("unexpected MBPP setup or reference code")
    ast.parse(mbpp["code"])
    for field, partition in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
        expected = [TEST_PREFIX + case[1] for case in NODE_MAP if case[0] == partition]
        if swe[field] != expected:
            raise ValueError("official F2P/P2P inventory changed")
    if swe["repo"] != MIRROR:
        raise ValueError("unexpected source repository")
    # Keep the original problem_statement byte-for-byte; never expand it to improve success.
    write_json(root / "host" / "source_rows.json", {"mbpp": mbpp, "swe": swe})
    write_json(
        root / "host" / "description_review_pending.json",
        {
            "task_id": "swe-smith:" + INSTANCE,
            "problem_statement_sha256": sha(swe["problem_statement"].encode()),
            "status": "pending_explicit_host_review_under_final_C_API",
            "content_changed": False,
        },
    )
    commits = {}
    for state, revision in COMMITS.items():
        commits[state] = json.loads(
            download(
                f"https://api.github.com/repos/{MIRROR}/commits/{revision}",
                root / "raw" / f"commit-{state}.json",
            )
        )
        if commits[state]["sha"] != revision:
            raise ValueError("GitHub commit mismatch")
        archive = root / "raw" / f"{state}-{revision}.tar.gz"
        download(f"https://codeload.github.com/{MIRROR}/tar.gz/{revision}", archive)
        extract(archive, root / "sources" / state)
    if [p["sha"] for p in commits["bug"]["parents"]] != [COMMITS["clean"]]:
        raise ValueError("bug commit is not based on the pinned clean mirror")
    if [p["sha"] for p in commits["test_removed"]["parents"]] != [COMMITS["bug"]]:
        raise ValueError("test removal commit is not based on the pinned bug commit")
    clean = root / "sources" / "clean"
    bug = root / "sources" / "bug"
    removed = root / "sources" / "test_removed"
    for state, directory in (("clean", clean), ("bug", bug)):
        if sha((directory / MODULE).read_bytes()) != SOURCE_HASHES[state]:
            raise ValueError("pinned source SHA256 mismatch")
        if sha((directory / TEST_FILE).read_bytes()) != SOURCE_HASHES["test"]:
            raise ValueError("restored test SHA256 mismatch")
    clean_tree, bug_tree, removed_tree = map(tree_hashes, (clean, bug, removed))
    if clean_tree.keys() != bug_tree.keys():
        raise ValueError("clean/bug file inventory mismatch")
    if [name for name in clean_tree if clean_tree[name] != bug_tree[name]] != [MODULE]:
        raise ValueError("unexpected changes outside the selected source module")
    expected_removed = {k: v for k, v in bug_tree.items() if k != TEST_FILE}
    if removed_tree != expected_removed:
        raise ValueError("test-removal snapshot differs beyond the declared test file")
    patch = root / "host" / "defect-injection.patch"
    patch.write_text(swe["patch"])
    paths = re.findall(r"^diff --git a/(\S+) b/(\S+)$", swe["patch"], re.M)
    if paths != [(MODULE, MODULE)]:
        raise ValueError("reference patch modifies an unexpected path")
    recovered = root / "sources" / "reference-restored"
    if not recovered.exists():
        shutil.copytree(bug, recovered)
        run(["git", "apply", "--check", "--reverse", str(patch)], cwd=recovered)
        run(["git", "apply", "--reverse", str(patch)], cwd=recovered)
    if tree_hashes(recovered) != clean_tree:
        raise ValueError("inverse patch did not reproduce the complete clean source tree")
    write_json(
        root / "host" / "recovery.json",
        {
            "commits": COMMITS,
            "upstream_commit": UPSTREAM_COMMIT,
            "dataset_revision": SWE_REV,
            "instance_id": INSTANCE,
            "patch_direction": "inject_defect",
            "reference_action": "apply_reverse",
            "patch_sha256": sha(patch.read_bytes()),
            "source_hashes": SOURCE_HASHES,
            "clean_tree": clean_tree,
            "bug_tree": bug_tree,
            "complete_tree_inverse_patch_match": True,
            "runtime_acceptance": "not_performed_by_fetch",
        },
    )
    print(
        "Fetched the two selected records; pinned source recovery verified statically.", flush=True
    )


def package_version(source: Path, supplied: str | None) -> str:
    candidates = []
    pyproject = source / "pyproject.toml"
    if pyproject.exists():
        value = tomllib.loads(pyproject.read_text()).get("project", {}).get("version")
        if isinstance(value, str):
            candidates.append(value)
    setup = source / "setup.cfg"
    if setup.exists():
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(setup)
        value = parser.get("metadata", "version", fallback=None)
        if value and re.fullmatch(r"\d+(?:\.\d+)+(?:[a-z0-9.]+)?", value):
            candidates.append(value)
    if supplied:
        if candidates and any(value != supplied for value in candidates):
            raise ValueError("package version conflicts with fixed source metadata")
        candidates.append(supplied)
    if not candidates or len(set(candidates)) != 1:
        raise ValueError(
            "cannot resolve source version; inspect metadata and pass --package-version"
        )
    version = candidates[0]
    if not re.fullmatch(r"\d+(?:\.\d+)+(?:[a-z0-9.]+)?", version):
        raise ValueError("unsupported package version")
    return version


def wheel_lock(directory: Path) -> tuple[str, dict]:
    packages = {}
    for path in sorted(directory.iterdir()):
        if path.suffix != ".whl":
            raise ValueError("only binary wheels may enter the image dependency directory")
        with zipfile.ZipFile(path) as wheel:
            metadata = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                raise ValueError("ambiguous wheel metadata")
            fields = BytesParser().parsebytes(wheel.read(metadata[0]))
        name = re.sub(r"[-_.]+", "-", fields["Name"]).lower()
        if name in packages or not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError("duplicate or invalid wheel distribution")
        packages[name] = {
            "version": fields["Version"],
            "file": path.name,
            "sha256": sha(path.read_bytes()),
        }
    if not {"sqlfluff", "pytest"} <= packages.keys():
        raise ValueError("required full-package dependencies were not resolved")
    lines = [
        f"{name}=={item['version']} --hash=sha256:{item['sha256']}"
        for name, item in sorted(packages.items())
    ]
    return "\n".join(lines) + "\n", packages


def build_image(
    root: Path, base: str | None, tag: str, supplied_version: str | None, dependency_lock: Path
) -> None:
    if not base or not re.fullmatch(r"[A-Za-z0-9._/:-]+@sha256:[0-9a-f]{64}", base):
        raise ValueError("--base-image must be an immutable Linux Python 3.11 image digest")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/:-]+", tag):
        raise ValueError("invalid image tag")
    directory = root / "image"
    directory.mkdir(exist_ok=True)
    version = package_version(root / "sources" / "clean", supplied_version)
    dependency_lock = dependency_lock.resolve(strict=True)
    expected_lock = dependency_lock.read_text()
    wheels = directory / "wheels"
    if not wheels.exists():
        with tempfile.TemporaryDirectory(prefix="wheels-", dir=directory) as temporary:
            staged = Path(temporary) / "wheels"
            staged.mkdir(mode=0o777)
            staged.chmod(0o777)
            # This trusted dependency download executes only inside Docker, never on host.
            run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--platform=linux/amd64",
                    "--user=65534:65534",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
                    "--mount",
                    f"type=bind,source={staged},target=/wheels",
                    "--mount",
                    f"type=bind,source={dependency_lock},target=/requirements.lock,readonly",
                    "--entrypoint=python",
                    base,
                    "-m",
                    "pip",
                    "download",
                    "--no-cache-dir",
                    "--only-binary=:all:",
                    "--dest",
                    "/wheels",
                    "--require-hashes",
                    "--requirement",
                    "/requirements.lock",
                ],
                timeout=1200,
            )
            staged.rename(wheels)
    lock, packages = wheel_lock(wheels)
    if lock != expected_lock:
        raise ValueError("downloaded dependency versions/hashes differ from the committed lock")
    receipt = directory / "dependencies.json"
    if receipt.exists():
        previous = json.loads(receipt.read_bytes())
        if previous["packages"] != packages or previous["base_image"] != base:
            raise ValueError("dependency hashes or base image differ from the first lock")
    if packages["sqlfluff"]["version"] != version:
        raise ValueError("wheel distribution version does not match the fixed source")
    write_json(
        receipt,
        {
            "packages": packages,
            "base_image": base,
            "resolution": "committed dependency lock verified by versions and SHA256 hashes",
        },
    )
    (directory / "requirements.lock").write_text(lock)
    remove_reference = (
        "import pathlib,sysconfig,shutil; "
        "root=pathlib.Path(sysconfig.get_paths()['purelib']); "
        "p=root/'sqlfluff'; assert p.is_dir(); shutil.rmtree(p); assert not p.exists(); "
        "[p.unlink() for p in root.glob('sqlfluff-*.dist-info/RECORD')]"
    )
    dockerfile = textwrap.dedent(f"""\
        FROM {base} AS dependencies
        COPY wheels /wheels
        COPY requirements.lock /requirements.lock
        RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels \\
            --require-hashes -r /requirements.lock \\
            && python -c "{remove_reference}" \\
            && rm -rf /wheels /requirements.lock
        FROM {base}
        COPY --from=dependencies /usr/local/lib/python3.11/site-packages/ \\
            /usr/local/lib/python3.11/site-packages/
        ENV PYTHONDONTWRITEBYTECODE=1
    """)
    (directory / "Dockerfile").write_text(dockerfile)
    output = run(
        [
            "docker",
            "build",
            "--platform=linux/amd64",
            "--network=none",
            "--tag",
            tag,
            str(directory),
        ],
        timeout=1200,
    )
    (directory / "build.log").write_text(output)
    info = json.loads(run(["docker", "image", "inspect", tag]))[0]
    if info["Os"] != "linux" or info["Architecture"] != "amd64" or info["Config"].get("Volumes"):
        raise ValueError("C sandbox requires a Linux image without declared volumes")
    write_json(
        directory / "image.json",
        {
            "image_id": info["Id"],
            "tag": tag,
            "platform": info["Os"] + "/" + info["Architecture"],
            "base_image": base,
            "dockerfile_sha256": sha(dockerfile.encode()),
            "lock_sha256": sha(lock.encode()),
            "sqlfluff_distribution_version": version,
            "kind": "project_custom_full_dependency_image_not_official_image_equivalence",
            "clean_sqlfluff_source_removed": True,
        },
    )
    print("Built the locked custom image; no candidate or reference was executed.", flush=True)


def snapshot(identifier: str, files: dict[str, bytes]) -> Snapshot:
    entries = tuple(sorted(files.items()))
    return Snapshot(identifier, entries, _hash(entries))


def repository_snapshot(root: Path, state: str, *, regression: bool = False) -> Snapshot:
    source = root / "sources" / state
    files = {
        p.relative_to(source).as_posix(): p.read_bytes()
        for p in sorted((source / "src" / "sqlfluff").rglob("*"))
        if p.is_file()
    }
    if not files or MODULE not in files:
        raise ValueError("candidate source package is unavailable")
    if regression:
        original = b'return s + (" " * gap)'
        if files[MODULE].count(original) != 1:
            raise ValueError("cannot construct the declared synthetic padding regression")
        files[MODULE] = files[MODULE].replace(original, b"return s")
    files[WRAPPER_PATH] = WRAPPER
    return snapshot("repo-regression" if regression else "repo-" + state, files)


def grade(root: Path, frozen: Snapshot, task: Task, image: str, label: str) -> dict:
    assert task.task_id is not None
    grader = Grader(
        {frozen.snapshot_id: Frozen(task.task_id, frozen, frozen.code_hash)},
        {task.task_id: task},
        image,
        Limits(seconds=25, memory_mb=768, pids=64),
    )
    result = grader.score(frozen.snapshot_id, task.task_id)
    detail = grader.details[(frozen.snapshot_id, task.task_id)]
    evidence = {
        "label": label,
        "result": result.model_dump(),
        "detail": asdict(detail),
        "source_hash": frozen.code_hash,
        "image": image,
    }
    write_json(root / "evidence" / (label + ".json"), evidence)
    print(label + ": " + result.status, flush=True)
    return evidence


def require_status(evidence: dict, expected: str) -> None:
    actual = evidence["result"]["status"]
    if actual != expected or evidence["detail"]["diagnostic_only"]:
        raise RuntimeError(f"{evidence['label']}: expected {expected}, observed {actual}")


def validate_sources(
    root: Path, rows: dict, snapshots: dict[str, Snapshot], image_record: dict, task: Task
) -> dict:
    """Real ingest plus trusted upstream QA; never manufacture a pytest report."""
    budget = {
        "max_main_steps": 8,
        "max_sub_calls": 4,
        "max_public_tests": 2,
        "max_code_revisions": 2,
        "max_generated_tokens": 1024,
        "wall_time_seconds": 180,
    }
    common = {
        "split": "train",
        "difficulty": "controlled-preflight",
        "description_reviewed": True,
        "audit_status": "approved",
        "budget": budget,
    }
    metadata = {
        **common,
        "task_family": "sqlfluff-cli-helpers-preflight",
        "entrypoint": "copatch_observe_helpers:observe",
        "allowed_files": [MODULE],
        "initial_snapshot": "repo-bug",
        "public_suite_id": "public/sqlfluff-helpers",
        "private_suite_id": "host-qa/sqlfluff-helpers",
        "description_code_review": {
            "description_sha256": "sha256:" + sha(rows["swe"]["problem_statement"].encode()),
            "reviewer": "A",
            "reason": (
                "Stage 1 source audit: the original fenced snippet is a public bug "
                "reproducer. It contains neither the reference patch/implementation "
                "nor the complete grading suite. Preserve the original statement."
            ),
        },
    }
    imported = ingest(
        "swe-smith",
        [rows["swe"]],
        revision=SWE_REV,
        license_id="MIT",
        known_revisions={"swe-smith": {SWE_REV}},
        metadata={INSTANCE: metadata},
        formal=True,
    )
    record = json.loads(imported.private_index)[0]
    if imported.tasks[0].description != rows["swe"]["problem_statement"]:
        raise ValueError("ingestion changed the official problem statement")
    if record.get("description_code_review") != metadata["description_code_review"]:
        raise ValueError("installed C adapter lacks the bound description-review API")
    write_json(root / "host" / "ingest-swe.json", record)
    (root / "host" / "public-swe-manifest.json").write_bytes(imported.public_manifest)
    suite_path = "public_tests/sqlfluff_helpers_test.py"
    original_tests = (root / "sources" / "bug" / TEST_FILE).read_bytes()
    if sha(original_tests) != SOURCE_HASHES["test"]:
        raise ValueError("upstream test bytes changed")
    # The original assertion code is unchanged. This loader imports the actual
    # candidate package before the upstream imports, using no sys.path mutation.
    loader = b"from copatch_observe_helpers import _helpers\n_helpers()\n"
    suite_files = ((suite_path, loader + original_tests),)
    mapping = {node: suite_path + "::" + node.split("::", 1)[1] for node in (*task.f2p, *task.p2p)}
    suite = RepositorySuite(
        metadata["private_suite_id"],
        task.task_id,
        suite_files,
        _hash(suite_files),
        tuple(mapping.values()),
        image_record["image_id"],
    )
    qa_assets = Assets(
        suite=suite,
        snapshots=snapshots,
        reference_id="repo-reference-restored",
        wrong_ids=("repo-regression",),
        f2p=tuple(mapping[n] for n in task.f2p),
        p2p=tuple(mapping[n] for n in task.p2p),
        platform=image_record["platform"],
        dependency_hash="sha256:" + image_record["lock_sha256"],
        runner_version="copatch-stage1-script-sha256:" + sha(Path(__file__).read_bytes()),
        trusted_implementations=True,
        description_reviewed=True,
    )
    result = validate(
        record,
        {"task_id": task.task_id, "split": "train"},
        qa_assets,
        limits=Limits(seconds=60, memory_mb=1024, pids=96),
    )
    evidence = {
        **asdict(result),
        "node_id_relocation": mapping,
        "original_test_sha256": SOURCE_HASHES["test"],
        "qa_suite_hash": suite.tests_hash,
        "scope": "trusted public-source QA, not adversarial private grading",
    }
    write_json(root / "evidence" / "ingest-validate-swe.json", evidence)
    if result.decision != "accept":
        raise RuntimeError("real C validate rejected the pinned sample: " + str(result.reasons))
    function_metadata = {
        **common,
        "task_family": "mbpp-first-repeated-char-preflight",
        "entrypoint": "solution:first_repeated_char",
        "allowed_files": ["solution.py"],
        "initial_snapshot": "mbpp-negative-control",
        "public_suite_id": "public/mbpp-602",
        "private_suite_id": "host-oracle/mbpp-602",
    }
    function_import = ingest(
        "mbpp",
        [rows["mbpp"]],
        revision=MBPP_REV,
        license_id="CC-BY-4.0",
        known_revisions={"mbpp": {MBPP_REV}},
        metadata={"602": function_metadata},
        formal=True,
    )
    (root / "host" / "ingest-mbpp.json").write_bytes(function_import.private_index)
    (root / "host" / "public-mbpp-manifest.json").write_bytes(function_import.public_manifest)
    return evidence


def verify(root: Path) -> None:
    image_record = json.loads((root / "image" / "image.json").read_bytes())
    image = image_record["image_id"]
    rows = json.loads((root / "host" / "source_rows.json").read_bytes())
    recovery = json.loads((root / "host" / "recovery.json").read_bytes())
    for state, key in (("bug", "bug_tree"), ("reference-restored", "clean_tree")):
        if tree_hashes(root / "sources" / state) != recovery[key]:
            raise ValueError("source snapshot drifted after static recovery")
    declarations = extract_cases((root / "sources" / "bug" / TEST_FILE).read_bytes())
    registration = {
        "schema_version": 1,
        "task_id": "swe-smith:" + INSTANCE,
        "f2p": [TEST_PREFIX + item[1] for item in declarations if item[0] == "f2p"],
        "p2p": [TEST_PREFIX + item[1] for item in declarations if item[0] == "p2p"],
        "repository_cases": [
            {
                "case_id": TEST_PREFIX + name,
                "source_path": WRAPPER_PATH,
                "function": "observe",
                "args_json": json.dumps([operation, args]),
                "expected_json": json.dumps(expected),
            }
            for _, name, operation, args, expected, _ in declarations
        ],
    }
    path = root / "host" / "repository-oracle.json"
    write_json(path, registration)
    task = load_task(path)
    counts = {}
    snapshots = {}
    for state, regression in (
        ("bug", False),
        ("reference-restored", False),
        ("reference-restored", True),
    ):
        frozen = repository_snapshot(root, state, regression=regression)
        snapshots[frozen.snapshot_id] = frozen
        save_snapshot(frozen, root / "host" / "snapshots" / (frozen.snapshot_id + ".json"))
        aggregate = grade(root, frozen, task, image, frozen.snapshot_id + "-aggregate")
        require_status(
            aggregate,
            "SUCCESS" if state == "reference-restored" and not regression else "TEST_FAILED",
        )
        outcomes = []
        for index, (case, declaration) in enumerate(zip(task.repository_cases, declarations)):
            # Use the same C Grader for per-node evidence, not candidate pytest reports.
            individual = Task(
                case.source_path,
                case.function,
                (Case(case.args_json, case.expected_json),),
                task_id=task.task_id,
            )
            result = grade(root, frozen, individual, image, frozen.snapshot_id + f"-node-{index}")
            should_fail = (state == "bug" and declaration[0] == "f2p") or (
                regression and declaration[1] == "test__cli__helpers__pad_line"
            )
            require_status(result, "TEST_FAILED" if should_fail else "SUCCESS")
            outcomes.append(
                {
                    "case_id": case.case_id,
                    "partition": declaration[0],
                    "assertions": declaration[5],
                    "status": result["result"]["status"],
                }
            )
        counts[frozen.snapshot_id] = outcomes
    mbpp = rows["mbpp"]
    pairs = []
    for expression in mbpp["test_list"]:
        parsed = ast.parse(expression).body
        if len(parsed) != 1 or not isinstance(parsed[0], ast.Assert):
            raise ValueError("unexpected MBPP public assertion")
        comparison = parsed[0].test
        if (
            not isinstance(comparison, ast.Compare)
            or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Eq)
            or not isinstance(comparison.left, ast.Call)
            or not isinstance(comparison.left.func, ast.Name)
            or comparison.left.func.id != "first_repeated_char"
            or comparison.left.keywords
        ):
            raise ValueError("unsupported MBPP assertion semantics")
        pairs.append(
            Case(
                json.dumps([ast.literal_eval(a) for a in comparison.left.args]),
                json.dumps(ast.literal_eval(comparison.comparators[0])),
            )
        )
    if len(pairs) != 3:
        raise ValueError("expected all three MBPP source assertions")
    function_task = Task("solution.py", "first_repeated_char", tuple(pairs), task_id="mbpp:602")
    function_results = {}
    for name, code, expected in (
        ("reference", mbpp["code"].encode(), "SUCCESS"),
        ("negative-control", b'def first_repeated_char(text):\n    return "None"\n', "TEST_FAILED"),
    ):
        frozen = snapshot("mbpp-" + name, {"solution.py": code})
        save_snapshot(frozen, root / "host" / "snapshots" / (frozen.snapshot_id + ".json"))
        result = grade(root, frozen, function_task, image, frozen.snapshot_id)
        require_status(result, expected)
        function_results[name] = result["result"]["status"]
    source_validation = validate_sources(root, rows, snapshots, image_record, task)
    write_json(
        root / "evidence" / "summary.json",
        {
            "status": "grading_interface_preflight_passed",
            "dataset_revision": SWE_REV,
            "instance_id": INSTANCE,
            "mbpp_revision": MBPP_REV,
            "mbpp_task_id": 602,
            "repository_nodes": counts,
            "mbpp": function_results,
            "node_count": 6,
            "assertion_count": 19,
            "image": image_record,
            "wrapper_sha256": sha(WRAPPER),
            "wrapper_modifiable_by_candidate": False,
            "problem_statement_preserved": True,
            "oracle_scope": (
                "host-only reconstruction of PUBLIC upstream tests, not unseen private tests"
            ),
            "benchmark_claim": (
                "controlled source/interface preflight, not complete benchmark evaluation"
            ),
            "original_upstream_pytest_runner": (
                "real C validate with relocated original public tests"
            ),
            "source_validation": source_validation,
            "formal_ingest": "both fixed source records passed; no training or held-out scoring",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "image", "verify", "all"))
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--base-image", help="python:3.11-slim@sha256:<immutable digest>")
    parser.add_argument("--image-tag", default="copatch-stage1-sqlfluff-preflight:20261117")
    parser.add_argument("--package-version", help="only if fixed source has no static version")
    parser.add_argument(
        "--dependency-lock",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/stage1_sqlfluff.requirements.lock",
    )
    parser.add_argument(
        "--description-reviewed",
        action="store_true",
        help="A has reviewed the unchanged official problem statement before real ingest/validate",
    )
    args = parser.parse_args()
    if args.phase in {"verify", "all"} and not args.description_reviewed:
        raise ValueError("review the unchanged source description, then use --description-reviewed")
    assets = args.assets_root.expanduser().resolve()
    if any((p / ".git").exists() for p in (assets, *assets.parents)):
        raise ValueError("asset root must be outside every Git checkout")
    root = assets / "preflight" / "stage1-data-20261117"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.phase in {"fetch", "all"}:
        fetch(root)
    if args.phase in {"image", "all"}:
        build_image(
            root, args.base_image, args.image_tag, args.package_version, args.dependency_lock
        )
    if args.phase in {"verify", "all"}:
        verify(root)


if __name__ == "__main__":
    main()
