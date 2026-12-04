"""Verify Docker Hub availability and layer-deduplicated disk size for a Stage 0 manifest."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from copatch_rl.manifest import DockerDiskAudit, FrozenManifest, verify_frozen_manifest

GIB = 1024**3


def _fetch_amd64_layers(
    image_ref: str,
    *,
    timeout_s: float = 20.0,
    retries: int = 3,
) -> tuple[bool, list[tuple[str, int]], str]:
    repo_part, _, tag = image_ref.partition(":")
    tag = tag or "latest"
    url = f"https://hub.docker.com/v2/repositories/{repo_part}/tags/{tag}/images"
    last_err = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            layers: list[tuple[str, int]] = []
            for img in data:
                if img.get("architecture") == "amd64":
                    for layer in img.get("layers", []):
                        digest = layer.get("digest")
                        if digest:
                            layers.append((str(digest), int(layer.get("size", 0))))
                    break
            if not layers:
                return False, [], "no amd64 layers returned"
            return True, layers, "ok"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if exc.code == 404:
                return False, [], last_err
            time.sleep(1.0 * (attempt + 1))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.0 * (attempt + 1))
    return False, [], last_err


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Stage 0 Docker Hub images and disk usage.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/stage0_manifest.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expansion-factor", type=float, default=2.3)
    parser.add_argument("--write", action="store_true", help="Write audit result back to manifest.")
    args = parser.parse_args(argv)

    manifest = FrozenManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    verify_frozen_manifest(manifest)

    docker_entries = [entry for entry in manifest.entries if entry.needs_docker]
    results: dict[str, tuple[bool, list[tuple[str, int]], str]] = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(_fetch_amd64_layers, str(entry.image_tag)): entry
            for entry in docker_entries
        }
        for future in as_completed(future_map):
            entry = future_map[future]
            results[entry.instance_id] = future.result()

    missing: list[str] = []
    gym_layers: dict[str, int] = {}
    heldout_layers: dict[str, int] = {}
    gym_count = 0
    heldout_count = 0

    for entry in docker_entries:
        ok, layers, err = results[entry.instance_id]
        if not ok:
            missing.append(f"{entry.instance_id} ({entry.image_tag}: {err})")
            continue
        target_map = heldout_layers if entry.split == "heldout" else gym_layers
        if entry.split == "heldout":
            heldout_count += 1
        else:
            gym_count += 1
        for digest, size in layers:
            target_map[digest] = size

    gym_comp_gb = round(sum(gym_layers.values()) / GIB, 2)
    heldout_comp_gb = round(sum(heldout_layers.values()) / GIB, 2)
    gym_disk_gb = round(gym_comp_gb * args.expansion_factor, 2)
    heldout_disk_gb = round(heldout_comp_gb * args.expansion_factor, 2)

    audit = DockerDiskAudit(
        verified_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        checked_images=len(docker_entries),
        available_images=len(docker_entries) - len(missing),
        missing_images=tuple(sorted(missing)),
        swe_gym_image_count=gym_count,
        swe_gym_dedup_compressed_gb=gym_comp_gb,
        swe_gym_estimated_disk_gb=gym_disk_gb,
        heldout_image_count=heldout_count,
        heldout_dedup_compressed_gb=heldout_comp_gb,
        heldout_estimated_disk_gb=heldout_disk_gb,
        uncompressed_expansion_factor=args.expansion_factor,
    )
    print(audit.model_dump_json(indent=2))

    if args.write:
        updated = manifest.model_copy(update={"docker_disk_audit": audit})
        verify_frozen_manifest(updated)
        args.manifest.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
