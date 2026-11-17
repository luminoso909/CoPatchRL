"""Verify explicitly configured local assets without contacting their sources.

File checksums are SHA-256 of the file bytes. A directory checksum is SHA-256
of the concatenated records of regular files sorted by UTF-8 POSIX relative
path bytes. Each record is the relative path, a NUL byte and the raw 32-byte
file digest. Empty directories do not contribute. Symlinks and special files
are rejected. Verify a stable tree and remove mutable transfer metadata before
recording the hash. The verifier checks revision syntax and the local digest
against the supplied registry. It does not get provenance from a remote.

For example, compute a digest from an explicitly chosen local file or directory:

    uv run python - /path/to/asset <<'PYTHON'
    import sys
    from pathlib import Path
    from copatch_rl.training.assets import asset_sha256

    print(asset_sha256(Path(sys.argv[1])))
    PYTHON
"""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, ValidationError

from copatch_rl.contracts import Role

_ROOT_ENV = "COPATCH_ASSETS_ROOT"
_GIT_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_SHA256 = re.compile(r"(?:sha256:)?([0-9a-fA-F]{64})")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_ASSET_ID = re.compile(r"[a-z][a-z0-9_]*")
_PLACEHOLDER = re.compile(r"^(?:placeholder|todo|tbd|pending|unknown|待选|待定)(?:$|[-_ ])", re.I)


class AssetError(ValueError):
    """An asset registry, its metadata or its local contents are invalid."""


class _ConfigModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _AssetSpec(_ConfigModel):
    logical_path: str
    enabled: bool = True
    model_id: str | None = None
    source: str | None = None
    model_family: str | None = None
    parameter_target: str | None = None
    revision: str = ""
    checksum: str = ""


class _LocalConfig(_ConfigModel):
    role_assets: dict[str, str]


class _AssetConfig(_ConfigModel):
    assets: dict[str, _AssetSpec]
    local: _LocalConfig


@dataclass(frozen=True)
class VerifiedAsset:
    asset_id: str
    path: Path
    revision: str
    checksum: str
    model_id: str | None
    source: str | None


@dataclass(frozen=True)
class VerifiedAssets:
    assets: dict[str, VerifiedAsset]
    role_assets: dict[str, str]


def _file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _regular_files(directory: Path) -> Iterable[Path]:
    for path in directory.iterdir():
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            yield from _regular_files(path)
        elif stat.S_ISREG(mode):
            yield path
        else:
            raise AssetError("asset contains a symlink or special file")


def asset_sha256(path: Path) -> str:
    """Return the deterministic SHA-256 digest of a regular file or directory."""
    mode = path.lstat().st_mode
    if stat.S_ISREG(mode):
        return _file_digest(path).hex()
    if not stat.S_ISDIR(mode):
        raise AssetError("asset is a symlink or special file")

    files = [(file.relative_to(path).as_posix().encode(), file) for file in _regular_files(path)]
    if not files:
        raise AssetError("asset directory contains no regular files")
    digest = hashlib.sha256()
    for relative_path, file in sorted(files):
        digest.update(relative_path)
        digest.update(b"\0")
        digest.update(_file_digest(file))
    return digest.hexdigest()


def _load_config(path: Path) -> _AssetConfig:
    try:
        with path.open("rb") as stream:
            config = _AssetConfig.model_validate(tomllib.load(stream))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise AssetError("cannot read a valid TOML asset registry") from error

    if any(_ASSET_ID.fullmatch(asset_id) is None for asset_id in config.assets):
        raise AssetError("invalid asset ID in registry")
    role_assets = config.local.role_assets
    if role_assets.keys() != {role.value for role in Role}:
        raise AssetError("local.role_assets must map main, planner, coder and reviewer")
    if role_assets[Role.MAIN] != "main_qwen":
        raise AssetError("Main must be bound to main_qwen")
    for role, asset_id in role_assets.items():
        if role != Role.MAIN and asset_id == "main_qwen":
            raise AssetError("Frozen Sub roles require separate asset IDs from Main")
        if asset_id not in config.assets or not config.assets[asset_id].enabled:
            raise AssetError(f"{role} must reference an enabled model asset")
    return config


def _asset_root(root: Path | None) -> Path:
    if root is None:
        configured = os.environ.get(_ROOT_ENV)
        if not configured:
            raise AssetError(f"set {_ROOT_ENV} or supply an explicit asset root")
        root = Path(configured)
    try:
        root = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise AssetError("asset root does not resolve to a directory") from error
    if not root.is_dir():
        raise AssetError("asset root is not a directory")
    return root


def _asset_path(root: Path, logical_path: str) -> Path:
    relative = PurePosixPath(logical_path)
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or ":" in logical_path
        or "\\" in logical_path
        or "\0" in logical_path
    ):
        raise AssetError("logical_path must be a relative POSIX path inside the asset root")

    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise AssetError("symlinks are not allowed in logical_path")
    return path


def _verify_asset(
    asset_id: str,
    spec: _AssetSpec,
    root: Path,
    model_asset: bool,
) -> VerifiedAsset:
    if _GIT_REVISION.fullmatch(spec.revision) is None or set(spec.revision) == {"0"}:
        raise AssetError("revision must be a non-placeholder, full Git commit hash")
    checksum = _SHA256.fullmatch(spec.checksum)
    if checksum is None or set(checksum[1]) == {"0"}:
        raise AssetError("checksum must be a non-placeholder SHA-256 digest")

    if model_asset or spec.model_id is not None:
        model_id = spec.model_id or ""
        if _MODEL_ID.fullmatch(model_id) is None or any(
            _PLACEHOLDER.match(part) for part in model_id.split("/")
        ):
            raise AssetError("model_id must be a real namespace/repository")
        if asset_id == "main_qwen" and (
            spec.model_family != "Qwen"
            or spec.parameter_target != "4B"
            or not model_id.startswith("Qwen/Qwen")
            or "4B" not in model_id.split("/", 1)[1].split("-")
        ):
            raise AssetError("Main requires a Qwen/Qwen…-4B repository and 4B configuration")
    elif (
        not spec.source
        or not spec.source.strip()
        or spec.source != spec.source.strip()
        or _PLACEHOLDER.match(spec.source)
        or any(char in spec.source for char in "<>")
    ):
        raise AssetError("data assets require an explicit, non-placeholder source")

    path = _asset_path(root, spec.logical_path)
    if model_asset and not path.is_dir():
        raise AssetError("model asset must be a directory")
    expected = checksum[1].lower()
    if asset_sha256(path) != expected:
        raise AssetError("SHA-256 mismatch")
    return VerifiedAsset(
        asset_id, path, spec.revision.lower(), expected, spec.model_id, spec.source
    )


def verify_assets(
    config_path: Path,
    *,
    root: Path | None = None,
    asset_ids: Iterable[str] | None = None,
) -> VerifiedAssets:
    """Validate role bindings and hash all enabled assets or the explicit selection."""
    config = _load_config(config_path)
    asset_root = _asset_root(root)
    enabled = {asset_id for asset_id, spec in config.assets.items() if spec.enabled}
    selected = enabled if asset_ids is None else set(asset_ids)
    if not selected or selected - enabled:
        raise AssetError("requested assets must exist and be enabled")

    model_ids = set(config.local.role_assets.values())
    assets = {}
    for asset_id in sorted(selected):
        try:
            assets[asset_id] = _verify_asset(
                asset_id, config.assets[asset_id], asset_root, asset_id in model_ids
            )
        except AssetError as error:
            raise AssetError(f"{asset_id}: {error}") from error
        except (OSError, UnicodeError) as error:
            raise AssetError(f"{asset_id}: cannot read local asset contents") from error
    return VerifiedAssets(assets, config.local.role_assets)


def add_verify_arguments(parser: argparse.ArgumentParser) -> None:
    """Share the verifier arguments between the standalone and app CLIs."""
    parser.add_argument("--config", type=Path, required=True, help="Asset registry TOML")
    parser.add_argument("--root", type=Path, help=f"Asset root (defaults to {_ROOT_ENV})")
    parser.add_argument(
        "--asset", dest="asset_ids", action="append", help="Select an enabled asset"
    )


def verify_command(args: argparse.Namespace) -> int:
    """Validate the selected assets and print the checked identities."""
    try:
        result = verify_assets(args.config, root=args.root, asset_ids=args.asset_ids)
    except AssetError as error:
        print(f"Asset verification failed: {error}", file=sys.stderr)
        return 1
    for asset in result.assets.values():
        print(f"{asset.asset_id}: verified {asset.revision} sha256:{asset.checksum}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local asset verifier CLI."""
    parser = argparse.ArgumentParser(
        description="Check local SHA-256 digests and pinned revision fields."
    )
    add_verify_arguments(parser)
    return verify_command(parser.parse_args(argv))


def copatch_main(argv: Sequence[str] | None = None) -> int:
    """Use B's CLI when installed, retaining A's standalone assets/train commands."""
    try:
        from copatch_rl.app.cli import main as app_main
    except ModuleNotFoundError as error:
        if error.name not in {"copatch_rl.app", "copatch_rl.app.cli"}:
            raise
    else:
        return app_main(None if argv is None else list(argv))

    parser = argparse.ArgumentParser(prog="copatch")
    commands = parser.add_subparsers(dest="command", required=True)
    assets = commands.add_parser("assets", help="Check registered local assets")
    subcommands = assets.add_subparsers(dest="asset_command", required=True)
    add_verify_arguments(subcommands.add_parser("verify", help="Check revisions and digests"))
    train = commands.add_parser("train", help="Train a Main adapter from verified local inputs")
    train.add_argument("--stage", choices=("sft", "grpo"), required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "assets":
        return verify_command(args)
    try:
        from copatch_rl.training.runner import run_training

        result = run_training(args.config, stage=args.stage, resume=args.resume)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(json.dumps({"error": type(error).__name__}), file=sys.stderr)
        return 2
