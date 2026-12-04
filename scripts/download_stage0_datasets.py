"""Download pinned SWE-Gym and SWE-bench Verified parquet files and export local JSONL.

Usage (initial download with explicit revisions):
  uv run --with huggingface-hub --with pyarrow python scripts/download_stage0_datasets.py \
      --raw-dir datasets/raw \
      --swe-gym-rev <rev> --swe-gym-lite-rev <rev> --verified-rev <rev>

Usage (reproduce exact Stage 0 inputs on cloud 4090 from frozen manifest):
  uv run --with huggingface-hub --with pyarrow python scripts/download_stage0_datasets.py \
      --from-manifest manifests/stage0_manifest.json --raw-dir datasets/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_parquet_to_jsonl(parquet_path: Path, jsonl_path: Path) -> int:
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return len(rows)


def _download_spec_list(args: argparse.Namespace) -> list[dict[str, str | None]]:
    if args.from_manifest is not None:
        manifest = json.loads(args.from_manifest.read_text(encoding="utf-8"))
        return [
            {
                "name": src["name"],
                "repo_id": src["repo_id"],
                "revision": src["revision"],
                "filename": src["filename"],
                "expected_sha256": src["raw_sha256"],
            }
            for src in manifest["sources"]
        ]
    if not (args.swe_gym_rev and args.swe_gym_lite_rev and args.verified_rev):
        raise SystemExit(
            "Provide either --from-manifest or all of "
            "--swe-gym-rev, --swe-gym-lite-rev, --verified-rev."
        )
    return [
        {
            "name": "swe_gym",
            "repo_id": "SWE-Gym/SWE-Gym",
            "revision": args.swe_gym_rev,
            "filename": "data/train-00000-of-00001.parquet",
            "expected_sha256": None,
        },
        {
            "name": "swe_gym_lite",
            "repo_id": "SWE-Gym/SWE-Gym-Lite",
            "revision": args.swe_gym_lite_rev,
            "filename": "data/train-00000-of-00001.parquet",
            "expected_sha256": None,
        },
        {
            "name": "swe_bench_verified",
            "repo_id": "SWE-bench/SWE-bench_Verified",
            "revision": args.verified_rev,
            "filename": "data/test-00000-of-00001.parquet",
            "expected_sha256": None,
        },
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download pinned Stage 0 SWE datasets.")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/raw"))
    parser.add_argument("--from-manifest", type=Path, help="Reproduce sources from manifest JSON.")
    parser.add_argument("--swe-gym-rev", help="Pinned HuggingFace revision for SWE-Gym/SWE-Gym.")
    parser.add_argument(
        "--swe-gym-lite-rev",
        help="Pinned HuggingFace revision for SWE-Gym/SWE-Gym-Lite.",
    )
    parser.add_argument(
        "--verified-rev",
        help="Pinned HuggingFace revision for SWE-bench/SWE-bench_Verified.",
    )
    parser.add_argument(
        "--skip-download-if-present",
        action="store_true",
        help="Reuse existing parquet/jsonl in raw-dir if already downloaded and hash-verified.",
    )
    args = parser.parse_args(argv)

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    specs = _download_spec_list(args)
    records: list[dict[str, object]] = []

    for spec in specs:
        name = str(spec["name"])
        repo_id = str(spec["repo_id"])
        revision = str(spec["revision"])
        filename = str(spec["filename"])
        expected_sha = spec["expected_sha256"]

        parquet_path = args.raw_dir / f"{name}.parquet"
        jsonl_path = args.raw_dir / f"{name}.jsonl"

        if not (args.skip_download_if_present and parquet_path.exists()):
            cached = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    revision=revision,
                )
            )
            shutil.copyfile(cached, parquet_path)

        actual_sha = _sha256_file(parquet_path)
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual_sha}"
            )
        row_count = _export_parquet_to_jsonl(parquet_path, jsonl_path)
        download_cmd = (
            f"huggingface-cli download --repo-type dataset {repo_id} {filename} "
            f"--revision {revision} --local-dir datasets/raw/{name}"
        )
        records.append(
            {
                "name": name,
                "repo_id": repo_id,
                "revision": revision,
                "filename": filename,
                "raw_sha256": actual_sha,
                "raw_bytes": parquet_path.stat().st_size,
                "row_count": row_count,
                "download_command": download_cmd,
            }
        )
        print(f"{name}: rows={row_count}, bytes={parquet_path.stat().st_size}, sha256={actual_sha}")

    (args.raw_dir / "sources.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
