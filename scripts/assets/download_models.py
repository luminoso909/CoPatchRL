"""Download only the pinned official model files, outside the Git checkout."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

from copatch_rl.training.assets import asset_sha256


def relative(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in value:
        raise ValueError("asset paths must be relative POSIX paths")
    return Path(*path.parts)


def verify_file(path: Path, spec: dict) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != spec["size"]:
        raise ValueError(f"asset file type/size mismatch: {spec['path']}")
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {spec['size']}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            sha256.update(chunk)
            blob.update(chunk)
    actual = sha256.hexdigest()
    if "sha256" in spec:
        valid = actual == spec["sha256"]
    else:
        valid = blob.hexdigest() == spec["git_blob_sha1"]
    if not valid:
        raise ValueError(f"official file digest mismatch: {spec['path']}")
    return actual


def download(manifest: Path, root: Path, asset_ids: list[str] | None = None) -> dict:
    from huggingface_hub import hf_hub_download

    root = root.expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if root == checkout or checkout in root.parents:
        raise ValueError("model asset root must be outside the Git checkout")
    source = json.loads(manifest.read_bytes())
    if source["schema_version"] != 1:
        raise ValueError("unsupported model source manifest")
    selected = [m for m in source["models"] if asset_ids is None or m["asset_id"] in asset_ids]
    if asset_ids is not None and set(asset_ids) != {m["asset_id"] for m in selected}:
        raise ValueError("unknown requested asset ID")
    reports = []
    for model in selected:
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError("a full immutable model revision is required")
        target = root / relative(model["logical_path"])
        staging = root / ".downloads" / relative(model["asset_id"])
        if target.is_symlink() or staging.is_symlink():
            raise ValueError("model directories cannot be symlinks")
        target.mkdir(parents=True, exist_ok=True)
        records = []
        for spec in model["files"]:
            destination = target / relative(spec["path"])
            if not destination.exists():
                print(f"downloading {model['asset_id']}/{spec['path']}", flush=True)
                downloaded = Path(
                    hf_hub_download(
                        model["model_id"],
                        spec["path"],
                        revision=model["revision"],
                        local_dir=staging,
                        token=False,
                    )
                )
                digest = verify_file(downloaded, spec)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(downloaded, destination)
            else:
                digest = verify_file(destination, spec)
            records.append({"path": spec["path"], "size": spec["size"], "sha256": digest})
        report = {
            key: model[key]
            for key in ("asset_id", "model_id", "revision", "source", "license", "logical_path")
        }
        report.update(files=records, bytes=sum(f["size"] for f in records))
        report["sha256"] = asset_sha256(target)
        checksums = root / "checksums"
        checksums.mkdir(parents=True, exist_ok=True)
        temporary = checksums / f".{model['asset_id']}.partial.json"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(checksums / f"{model['asset_id']}.json")
        reports.append(report)
        print(f"verified {model['asset_id']}: {report['sha256']}", flush=True)
    return {"schema_version": 1, "models": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--asset-id", action="append")
    args = parser.parse_args()
    download(args.manifest, args.root, args.asset_id)


if __name__ == "__main__":
    main()
