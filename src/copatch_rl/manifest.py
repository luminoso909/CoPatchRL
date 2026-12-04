"""Stage 0 frozen dataset manifest generation, verification, and public/private materialization."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from copatch_rl.contracts import (
    CONTRACT_VERSION,
    ContractModel,
    Difficulty,
    NonEmpty,
    PublicTaskSpec,
    TaskSpec,
)

MANIFEST_VERSION = 1

DEFAULT_SWE_GYM_REPOS: tuple[str, ...] = (
    "getmoto/moto",
    "python/mypy",
    "iterative/dvc",
    "pydantic/pydantic",
    "conan-io/conan",
    "facebookresearch/hydra",
)

SPLIT_QUOTAS: dict[str, dict[Difficulty, int]] = {
    "train": {Difficulty.EASY: 30, Difficulty.MEDIUM: 30, Difficulty.HARD: 20},
    "dev": {Difficulty.EASY: 8, Difficulty.MEDIUM: 8, Difficulty.HARD: 4},
    "sft_synthetic": {Difficulty.EASY: 40, Difficulty.MEDIUM: 40, Difficulty.HARD: 20},
    "heldout": {Difficulty.EASY: 20, Difficulty.MEDIUM: 20, Difficulty.HARD: 10},
}

SUBSET_QUOTAS: dict[str, tuple[str, dict[Difficulty, int]]] = {
    "smoke_6": ("train", {Difficulty.EASY: 2, Difficulty.MEDIUM: 2, Difficulty.HARD: 2}),
    "sft_real_50": ("train", {Difficulty.EASY: 20, Difficulty.MEDIUM: 20, Difficulty.HARD: 10}),
    "api_transfer_10": ("heldout", {Difficulty.EASY: 0, Difficulty.MEDIUM: 0, Difficulty.HARD: 10}),
}

SWE_BENCH_DIFFICULTY_MAP: dict[str, Difficulty] = {
    "<15 min fix": Difficulty.EASY,
    "15 min - 1 hour": Difficulty.MEDIUM,
    "1-4 hours": Difficulty.HARD,
    ">4 hours": Difficulty.HARD,
}


class DatasetSourceRecord(ContractModel):
    """Pinned upstream dataset artifact record (revision, file hash, download command)."""

    name: Literal["swe_gym", "swe_gym_lite", "swe_bench_verified"]
    repo_id: NonEmpty
    revision: NonEmpty
    filename: NonEmpty
    raw_sha256: NonEmpty
    raw_bytes: PositiveInt
    row_count: PositiveInt
    download_command: NonEmpty


class PatchStats(ContractModel):
    """Offline size statistics extracted from the reference patch."""

    files_changed: NonNegativeInt
    lines_added: NonNegativeInt
    lines_deleted: NonNegativeInt
    effective_lines: NonNegativeInt


class ManifestEntry(ContractModel):
    """Frozen task index entry (contains metadata only; no patches or hidden test names)."""

    instance_id: NonEmpty
    split: Literal["train", "dev", "sft_synthetic", "heldout"]
    subsets: tuple[Literal["smoke_6", "sft_real_50", "api_transfer_10"], ...] = ()
    source: Literal["swe_gym", "swe_gym_lite", "swe_bench_verified"]
    repo: NonEmpty
    version: str = ""
    base_commit: NonEmpty
    needs_docker: bool
    image_tag: NonEmpty | None = None
    difficulty: Difficulty
    difficulty_basis: Literal["patch_size", "human_time"]
    human_time_label: str | None = None
    patch_stats: PatchStats
    f2p_count: PositiveInt
    p2p_count: NonNegativeInt
    no_regression_tests: bool = False

    @model_validator(mode="after")
    def check_entry_invariants(self) -> Self:
        if self.needs_docker and self.image_tag is None:
            raise ValueError("needs_docker=True requires a nonempty image_tag")
        if not self.needs_docker and self.image_tag is not None:
            raise ValueError("needs_docker=False must keep image_tag=None")
        if self.no_regression_tests != (self.p2p_count == 0):
            raise ValueError("no_regression_tests must match p2p_count == 0")
        if self.source == "swe_bench_verified":
            if self.difficulty_basis != "human_time" or not self.human_time_label:
                raise ValueError("swe_bench_verified requires difficulty_basis='human_time'")
        else:
            if self.difficulty_basis != "patch_size":
                raise ValueError("swe_gym sources require difficulty_basis='patch_size'")
        return self


class DockerDiskAudit(ContractModel):
    """Verified Docker Hub availability and layer-deduplicated disk footprint estimate."""

    verified_at: NonEmpty
    checked_images: NonNegativeInt
    available_images: NonNegativeInt
    missing_images: tuple[str, ...] = ()
    swe_gym_image_count: NonNegativeInt
    swe_gym_dedup_compressed_gb: float = Field(ge=0)
    swe_gym_estimated_disk_gb: float = Field(ge=0)
    heldout_image_count: NonNegativeInt
    heldout_dedup_compressed_gb: float = Field(ge=0)
    heldout_estimated_disk_gb: float = Field(ge=0)
    uncompressed_expansion_factor: float = Field(gt=0, default=2.3)
    target_per_stage_disk_gb: tuple[float, float] = (40.0, 60.0)


class FrozenManifest(ContractModel):
    """Top-level Stage 0 frozen manifest shared in Git (zero hidden test leakage)."""

    manifest_version: Literal[1] = MANIFEST_VERSION
    contract_version: Literal[3] = CONTRACT_VERSION
    seed: NonNegativeInt
    selected_swe_gym_repos: tuple[NonEmpty, ...]
    selection_rules: dict[str, str]
    sources: tuple[DatasetSourceRecord, ...]
    pool_statistics: dict[str, object]
    entries: tuple[ManifestEntry, ...]
    docker_disk_audit: DockerDiskAudit | None = None


def parse_patch_stats(patch_text: str) -> PatchStats:
    """Compute files changed and added/deleted line counts from a unified git diff."""
    files: list[str] = []
    added = 0
    deleted = 0
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            match = re.match(r"diff --git a/(.*?) b/(.*)", line)
            if match is not None:
                path = match.group(2)
                if path not in files:
                    files.append(path)
        elif line.startswith(("+++ ", "--- ")):
            continue
        elif line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return PatchStats(
        files_changed=len(files),
        lines_added=added,
        lines_deleted=deleted,
        effective_lines=added + deleted,
    )


def classify_swe_gym_difficulty(stats: PatchStats) -> Difficulty:
    """Classify a SWE-Gym task offline from its reference patch size.

    v3 spec:
    - easy:   1 file and effective_lines <= 15
    - medium: 1 file (16..50 lines) or 2 files (<= 50 lines)
    - hard:   >= 3 files or effective_lines > 50
    """
    if stats.files_changed <= 0:
        raise ValueError("reference patch must touch at least one file")
    if stats.files_changed >= 3 or stats.effective_lines > 50:
        return Difficulty.HARD
    if stats.files_changed == 1 and stats.effective_lines <= 15:
        return Difficulty.EASY
    if stats.files_changed in (1, 2) and stats.effective_lines <= 50:
        return Difficulty.MEDIUM
    return Difficulty.HARD


def classify_swe_bench_difficulty(raw_label: str) -> Difficulty:
    """Map SWE-bench Verified official human-time difficulty labels to Difficulty."""
    normalized = raw_label.strip()
    if normalized not in SWE_BENCH_DIFFICULTY_MAP:
        raise ValueError(f"Unknown SWE-bench Verified difficulty label: {raw_label!r}")
    return SWE_BENCH_DIFFICULTY_MAP[normalized]


def swe_gym_image_tag(instance_id: str) -> str:
    """Derive the prebuilt SWE-Gym Docker Hub image tag for an instance."""
    slug = instance_id.lower().replace("__", "_s_")
    return f"xingyaoww/sweb.eval.x86_64.{slug}:latest"


def swe_bench_verified_image_tag(row: Mapping[str, object]) -> str:
    """Return the official SWE-bench Verified Docker image tag."""
    explicit = str(row.get("image") or "").strip()
    if explicit:
        return explicit
    instance_id = str(row["instance_id"])
    slug = instance_id.lower().replace("__", "_1776_")
    return f"swebench/sweb.eval.x86_64.{slug}:latest"


def parse_test_list(raw: object) -> tuple[str, ...]:
    """Normalize a dataset test-case column (JSON string or sequence) into a tuple."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ()
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON list for test column, got {type(parsed).__name__}")
        return tuple(str(item) for item in parsed)
    if isinstance(raw, Sequence):
        return tuple(str(item) for item in raw)
    raise ValueError(f"Unsupported test column type: {type(raw).__name__}")


def _proportional_quotas(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Allocate `total` integer slots proportionally via Hamilton largest-remainder method."""
    if total < 0:
        raise ValueError("total quota must be non-negative")
    available = sum(counts.values())
    if available < total:
        raise ValueError(f"Not enough candidates ({available}) to fill quota ({total})")
    if total == 0:
        return {k: 0 for k in counts}

    raw_shares = {k: (counts[k] * total) / available for k in sorted(counts)}
    alloc = {k: min(counts[k], int(share)) for k, share in raw_shares.items()}
    remainder = total - sum(alloc.values())
    if remainder > 0:
        order = sorted(
            counts,
            key=lambda k: (-(raw_shares[k] - alloc[k]), -counts[k], k),
        )
        for key in order:
            if remainder == 0:
                break
            if alloc[key] < counts[key]:
                alloc[key] += 1
                remainder -= 1
    return alloc


def _stratified_sample_by_repo(
    candidates: Sequence[Mapping[str, object]],
    count: int,
    rng: random.Random,
    *,
    prefer_keys: Sequence[str] | None = None,
) -> list[Mapping[str, object]]:
    """Sample `count` rows proportionally across `repo` with deterministic tie-breaking.

    When `prefer_keys` is provided, candidates are grouped into priority tiers (higher tier
    first) before sampling proportionally across repos inside the boundary tier.
    """
    if count == 0:
        return []
    if len(candidates) < count:
        raise ValueError(f"Cannot sample {count} rows from pool of size {len(candidates)}")

    def sample_tier(tier: Sequence[Mapping[str, object]], need: int) -> list[Mapping[str, object]]:
        if need == len(tier):
            return sorted(tier, key=lambda r: str(r["instance_id"]))
        by_repo: dict[str, list[Mapping[str, object]]] = defaultdict(list)
        for row in tier:
            by_repo[str(row["repo"])].append(row)
        quotas = _proportional_quotas({repo: len(rows) for repo, rows in by_repo.items()}, need)
        chosen: list[Mapping[str, object]] = []
        for repo in sorted(by_repo):
            q = quotas[repo]
            if q == 0:
                continue
            pool = sorted(by_repo[repo], key=lambda r: str(r["instance_id"]))
            rng.shuffle(pool)
            chosen.extend(pool[:q])
        return sorted(chosen, key=lambda r: str(r["instance_id"]))

    if not prefer_keys:
        return sample_tier(candidates, count)

    tiers: dict[tuple[int, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in candidates:
        tier_key = tuple(1 if row.get(flag) else 0 for flag in prefer_keys)
        tiers[tier_key].append(row)

    selected: list[Mapping[str, object]] = []
    remaining = count
    for tier_key in sorted(tiers, reverse=True):
        if remaining == 0:
            break
        tier_rows = tiers[tier_key]
        if len(tier_rows) <= remaining:
            selected.extend(sorted(tier_rows, key=lambda r: str(r["instance_id"])))
            remaining -= len(tier_rows)
        else:
            selected.extend(sample_tier(tier_rows, remaining))
            remaining = 0
    return sorted(selected, key=lambda r: str(r["instance_id"]))


def _annotate_swe_gym(
    gym_rows: Sequence[Mapping[str, object]],
    lite_ids: set[str],
    selected_repos: tuple[str, ...],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Compute offline difficulty and filter statistics for SWE-Gym candidates."""
    selected_set = set(selected_repos)
    full_by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    filtered_by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    lite_filtered_by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    dropped_reasons: Counter[str] = Counter()
    annotated: list[dict[str, object]] = []

    for row in gym_rows:
        iid = str(row["instance_id"])
        repo = str(row["repo"])
        ps = str(row.get("problem_statement") or "").strip()
        patch = str(row.get("patch") or "")
        f2p = parse_test_list(row.get("FAIL_TO_PASS"))
        p2p = parse_test_list(row.get("PASS_TO_PASS"))
        stats = parse_patch_stats(patch)

        if not ps:
            dropped_reasons["empty_problem_statement"] += 1
            continue
        if stats.files_changed == 0:
            dropped_reasons["empty_patch"] += 1
            continue
        if not f2p:
            dropped_reasons["empty_fail_to_pass"] += 1
            continue

        difficulty = classify_swe_gym_difficulty(stats)
        full_by_repo[repo][difficulty.value] += 1
        if repo not in selected_set:
            dropped_reasons["repo_not_selected"] += 1
            continue

        in_lite = iid in lite_ids
        filtered_by_repo[repo][difficulty.value] += 1
        if in_lite:
            lite_filtered_by_repo[repo][difficulty.value] += 1

        annotated.append(
            {
                "instance_id": iid,
                "repo": repo,
                "version": str(row.get("version") or ""),
                "base_commit": str(row["base_commit"]),
                "problem_statement": ps,
                "patch": patch,
                "test_patch": str(row.get("test_patch") or ""),
                "fail_to_pass": f2p,
                "pass_to_pass": p2p,
                "source": "swe_gym_lite" if in_lite else "swe_gym",
                "in_lite": in_lite,
                "difficulty": difficulty,
                "patch_stats": stats,
                "is_single_file": stats.files_changed == 1,
                "is_multifile": stats.files_changed >= 2,
                "is_three_plus_files": stats.files_changed >= 3,
            }
        )

    pool_stats = {
        "swe_gym_total_rows": len(gym_rows),
        "swe_gym_lite_total_rows": len(lite_ids),
        "swe_gym_full_by_repo": {r: dict(c) for r, c in sorted(full_by_repo.items())},
        "swe_gym_selected_pool_total": len(annotated),
        "swe_gym_selected_by_repo": {r: dict(c) for r, c in sorted(filtered_by_repo.items())},
        "swe_gym_selected_lite_by_repo": {
            r: dict(c) for r, c in sorted(lite_filtered_by_repo.items())
        },
        "swe_gym_dropped_reasons": dict(dropped_reasons),
    }
    return annotated, pool_stats


def _annotate_swe_bench_verified(
    verified_rows: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Compute official difficulty breakdown and validate SWE-bench Verified candidates."""
    by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    by_raw_label: Counter[str] = Counter()
    annotated: list[dict[str, object]] = []

    for row in verified_rows:
        iid = str(row["instance_id"])
        repo = str(row["repo"])
        ps = str(row.get("problem_statement") or "").strip()
        patch = str(row.get("patch") or "")
        raw_label = str(row["difficulty"]).strip()
        difficulty = classify_swe_bench_difficulty(raw_label)
        f2p = parse_test_list(row.get("FAIL_TO_PASS"))
        p2p = parse_test_list(row.get("PASS_TO_PASS"))
        stats = parse_patch_stats(patch)

        if not ps or not f2p:
            raise ValueError(f"SWE-bench Verified row {iid} missing problem_statement or F2P")

        by_repo[repo][difficulty.value] += 1
        by_raw_label[raw_label] += 1
        annotated.append(
            {
                "instance_id": iid,
                "repo": repo,
                "version": str(row.get("version") or ""),
                "base_commit": str(row["base_commit"]),
                "problem_statement": ps,
                "patch": patch,
                "test_patch": str(row.get("test_patch") or ""),
                "eval_script": str(row.get("eval_script") or ""),
                "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
                "log_parser": str(row.get("log_parser") or ""),
                "fail_to_pass": f2p,
                "pass_to_pass": p2p,
                "source": "swe_bench_verified",
                "image_tag": swe_bench_verified_image_tag(row),
                "difficulty": difficulty,
                "human_time_label": raw_label,
                "is_over_4h": raw_label == ">4 hours",
                "patch_stats": stats,
            }
        )

    pool_stats = {
        "swe_bench_verified_total_rows": len(verified_rows),
        "swe_bench_verified_by_raw_label": dict(by_raw_label),
        "swe_bench_verified_by_repo": {r: dict(c) for r, c in sorted(by_repo.items())},
    }
    return annotated, pool_stats


def _select_smoke_6(
    sft_real_50_rows: Sequence[Mapping[str, object]],
    rng: random.Random,
) -> set[str]:
    """Select 2E / 2M / 2H smoke tasks from sft_real_50 maximizing distinct repo coverage."""
    chosen: set[str] = set()
    used_repos: set[str] = set()
    for diff in (Difficulty.HARD, Difficulty.MEDIUM, Difficulty.EASY):
        need = SUBSET_QUOTAS["smoke_6"][1][diff]
        pool = [r for r in sft_real_50_rows if r["difficulty"] == diff]
        pool.sort(key=lambda r: str(r["instance_id"]))
        rng.shuffle(pool)
        fresh = [r for r in pool if str(r["repo"]) not in used_repos]
        reused = [r for r in pool if str(r["repo"]) in used_repos]
        picked: list[Mapping[str, object]] = []
        for candidate in fresh + reused:
            if len(picked) == need:
                break
            if any(str(candidate["repo"]) == str(p["repo"]) for p in picked) and len(fresh) >= need:
                continue
            picked.append(candidate)
            used_repos.add(str(candidate["repo"]))
        if len(picked) != need:
            raise ValueError(f"Failed to sample {need} smoke_6 rows for difficulty {diff.value}")
        chosen.update(str(r["instance_id"]) for r in picked)
    return chosen


def build_stage0_manifest(
    *,
    swe_gym_rows: Sequence[Mapping[str, object]],
    swe_gym_lite_rows: Sequence[Mapping[str, object]],
    swe_bench_verified_rows: Sequence[Mapping[str, object]],
    sources: Sequence[DatasetSourceRecord],
    selected_swe_gym_repos: Sequence[str] = DEFAULT_SWE_GYM_REPOS,
    seed: int = 20260401,
) -> tuple[FrozenManifest, list[PublicTaskSpec], list[TaskSpec], dict[str, dict[str, object]]]:
    """Build and verify the frozen 250-task Stage 0 manifest and split public/private views."""
    repos_tuple = tuple(selected_swe_gym_repos)
    if not 5 <= len(repos_tuple) <= 6:
        raise ValueError("Stage 0 requires selecting 5-6 high-frequency SWE-Gym repositories")

    rng = random.Random(seed)
    lite_ids = {str(row["instance_id"]) for row in swe_gym_lite_rows}
    gym_pool, gym_stats = _annotate_swe_gym(swe_gym_rows, lite_ids, repos_tuple)
    ver_pool, ver_stats = _annotate_swe_bench_verified(swe_bench_verified_rows)

    gym_by_diff: dict[Difficulty, list[dict[str, object]]] = defaultdict(list)
    for row in gym_pool:
        gym_by_diff[row["difficulty"]].append(row)  # type: ignore[index]

    split_rows: dict[str, list[dict[str, object]]] = {
        "train": [],
        "dev": [],
        "sft_synthetic": [],
        "heldout": [],
    }
    used_ids: set[str] = set()

    # Sample SWE-Gym splits sequentially per difficulty to guarantee 0 overlap.
    # Docker splits (train + dev) get first claim on Lite Easy/Medium and multi-file Hard.
    for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        if diff == Difficulty.EASY:
            prefer = ("in_lite",)
        elif diff == Difficulty.MEDIUM:
            prefer = ("in_lite", "is_single_file")
        else:
            prefer = ("is_three_plus_files", "is_multifile")

        # Draw train + dev jointly first so train/dev share the same distribution cleanly,
        # then split train vs dev stratified by repo, and draw sft_synthetic from remaining pool.
        docker_total = SPLIT_QUOTAS["train"][diff] + SPLIT_QUOTAS["dev"][diff]
        avail_for_docker = [r for r in gym_by_diff[diff] if str(r["instance_id"]) not in used_ids]
        docker_batch = _stratified_sample_by_repo(
            avail_for_docker, docker_total, rng, prefer_keys=prefer
        )
        dev_batch = _stratified_sample_by_repo(docker_batch, SPLIT_QUOTAS["dev"][diff], rng)
        dev_ids = {str(r["instance_id"]) for r in dev_batch}
        train_batch = [r for r in docker_batch if str(r["instance_id"]) not in dev_ids]

        split_rows["train"].extend(train_batch)  # type: ignore[arg-type]
        split_rows["dev"].extend(dev_batch)  # type: ignore[arg-type]
        used_ids.update(str(r["instance_id"]) for r in docker_batch)

        avail_for_syn = [r for r in gym_by_diff[diff] if str(r["instance_id"]) not in used_ids]
        syn_batch = _stratified_sample_by_repo(
            avail_for_syn, SPLIT_QUOTAS["sft_synthetic"][diff], rng, prefer_keys=prefer
        )
        split_rows["sft_synthetic"].extend(syn_batch)  # type: ignore[arg-type]
        used_ids.update(str(r["instance_id"]) for r in syn_batch)

    # Sample SWE-bench Verified heldout (20E / 20M / 10H).
    ver_by_diff: dict[Difficulty, list[dict[str, object]]] = defaultdict(list)
    for row in ver_pool:
        ver_by_diff[row["difficulty"]].append(row)  # type: ignore[index]

    for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        need = SPLIT_QUOTAS["heldout"][diff]
        if diff == Difficulty.HARD:
            # Preserve official >4h representation proportionally (1 of 3 when sampling 10 of 45).
            over_4h = [r for r in ver_by_diff[diff] if r["is_over_4h"]]
            one_to_4h = [r for r in ver_by_diff[diff] if not r["is_over_4h"]]
            take_over = min(len(over_4h), 1) if need >= 5 else 0
            picked = _stratified_sample_by_repo(over_4h, take_over, rng)
            picked.extend(_stratified_sample_by_repo(one_to_4h, need - len(picked), rng))
        else:
            picked = _stratified_sample_by_repo(ver_by_diff[diff], need, rng)
        split_rows["heldout"].extend(picked)  # type: ignore[arg-type]

    # Sample named subsets strictly inside train and heldout.
    sft_real_50_rows: list[Mapping[str, object]] = []
    for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        train_diff_rows = [r for r in split_rows["train"] if r["difficulty"] == diff]
        sft_real_50_rows.extend(
            _stratified_sample_by_repo(train_diff_rows, SUBSET_QUOTAS["sft_real_50"][1][diff], rng)
        )
    sft_real_50_ids = {str(r["instance_id"]) for r in sft_real_50_rows}
    smoke_6_ids = _select_smoke_6(sft_real_50_rows, rng)
    api_transfer_10_ids = {
        str(r["instance_id"]) for r in split_rows["heldout"] if r["difficulty"] == Difficulty.HARD
    }

    entries: list[ManifestEntry] = []
    public_tasks: list[PublicTaskSpec] = []
    grader_tasks: list[TaskSpec] = []
    grader_extras: dict[str, dict[str, object]] = {}

    for split_name in ("train", "dev", "sft_synthetic", "heldout"):
        rows_sorted = sorted(split_rows[split_name], key=lambda r: str(r["instance_id"]))
        for row in rows_sorted:
            iid = str(row["instance_id"])
            needs_docker = split_name != "sft_synthetic"
            if split_name == "heldout":
                image_tag: str | None = str(row["image_tag"])
                diff_basis: Literal["patch_size", "human_time"] = "human_time"
                human_label: str | None = str(row["human_time_label"])
            else:
                image_tag = swe_gym_image_tag(iid) if needs_docker else None
                diff_basis = "patch_size"
                human_label = None

            subsets: list[Literal["smoke_6", "sft_real_50", "api_transfer_10"]] = []
            if iid in smoke_6_ids:
                subsets.append("smoke_6")
            if iid in sft_real_50_ids:
                subsets.append("sft_real_50")
            if iid in api_transfer_10_ids:
                subsets.append("api_transfer_10")

            f2p: tuple[str, ...] = row["fail_to_pass"]  # type: ignore[assignment]
            p2p: tuple[str, ...] = row["pass_to_pass"]  # type: ignore[assignment]
            stats: PatchStats = row["patch_stats"]  # type: ignore[assignment]
            source_name: Literal["swe_gym", "swe_gym_lite", "swe_bench_verified"] = row["source"]  # type: ignore[assignment]
            difficulty: Difficulty = row["difficulty"]  # type: ignore[assignment]

            entries.append(
                ManifestEntry(
                    instance_id=iid,
                    split=split_name,  # type: ignore[arg-type]
                    subsets=tuple(subsets),
                    source=source_name,
                    repo=str(row["repo"]),
                    version=str(row.get("version") or ""),
                    base_commit=str(row["base_commit"]),
                    needs_docker=needs_docker,
                    image_tag=image_tag,
                    difficulty=difficulty,
                    difficulty_basis=diff_basis,
                    human_time_label=human_label,
                    patch_stats=stats,
                    f2p_count=len(f2p),
                    p2p_count=len(p2p),
                    no_regression_tests=(len(p2p) == 0),
                )
            )
            task = TaskSpec(
                instance_id=iid,
                repo=str(row["repo"]),
                base_commit=str(row["base_commit"]),
                problem_statement=str(row["problem_statement"]),
                split=split_name,  # type: ignore[arg-type]
                source=source_name,
                image_tag=image_tag,
                difficulty=difficulty,
                difficulty_basis=diff_basis,
                reference_patch=str(row["patch"]),
                fail_to_pass=f2p,
                pass_to_pass=p2p,
            )
            grader_tasks.append(task)
            public_tasks.append(task.public_view())
            grader_extras[iid] = {
                "instance_id": iid,
                "split": split_name,
                "source": source_name,
                "repo": str(row["repo"]),
                "version": str(row.get("version") or ""),
                "base_commit": str(row["base_commit"]),
                "image_tag": image_tag,
                "test_patch": str(row.get("test_patch") or ""),
                "eval_script": str(row.get("eval_script") or ""),
                "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
                "log_parser": str(row.get("log_parser") or ""),
            }

    manifest = FrozenManifest(
        seed=seed,
        selected_swe_gym_repos=repos_tuple,
        selection_rules={
            "swe_gym_repos": (
                "6 lightweight pure-Python SWE-Gym repos with high Lite coverage and compact "
                "Docker images (excluding heavy MONAI/Modin/Pandas/Bokeh images)."
            ),
            "swe_gym_difficulty": (
                "Offline reference-patch size: easy=(1 file & <=15 lines), "
                "medium=(1 file 16-50 lines or 2 files <=50 lines), "
                "hard=(>=3 files or >50 lines)."
            ),
            "swe_gym_priority": (
                "Easy & single-file Medium prioritize SWE-Gym-Lite; multi-file Hard "
                "(preferring >=3 files, then >=2 files) is drawn from full SWE-Gym."
            ),
            "swe_bench_verified_difficulty": (
                "Official human-time labels: '<15 min fix'->easy, '15 min - 1 hour'->medium, "
                "'1-4 hours' & '>4 hours'->hard; proportionally stratified across repositories."
            ),
            "subsets": (
                "smoke_6 (2E/2M/2H) ⊂ sft_real_50 (20E/20M/10H) ⊂ train (80); "
                "api_transfer_10 (10H) ⊂ heldout (50). Zero extra tasks or images."
            ),
        },
        sources=tuple(sources),
        pool_statistics={**gym_stats, **ver_stats},
        entries=tuple(entries),
    )
    verify_frozen_manifest(manifest)
    return manifest, public_tasks, grader_tasks, grader_extras


def verify_frozen_manifest(manifest: FrozenManifest) -> dict[str, object]:
    """Validate all Stage 0 invariants; raise ValueError on any leakage or quota mismatch."""
    entries = manifest.entries
    expected_total = sum(sum(q.values()) for q in SPLIT_QUOTAS.values())
    if len(entries) != expected_total:
        raise ValueError(f"Expected {expected_total} total entries, got {len(entries)}")

    seen_ids: set[str] = set()
    seen_images: set[str] = set()
    split_diff_counts: dict[str, Counter[Difficulty]] = defaultdict(Counter)
    subset_diff_counts: dict[str, Counter[Difficulty]] = defaultdict(Counter)
    gym_repos: set[str] = set()
    heldout_repos: set[str] = set()
    split_repos: dict[str, Counter[str]] = defaultdict(Counter)
    source_counts: Counter[str] = Counter()
    no_reg_counts: Counter[str] = Counter()
    multifile_hard_counts: Counter[str] = Counter()

    for entry in entries:
        if entry.instance_id in seen_ids:
            raise ValueError(f"Duplicate instance_id across splits: {entry.instance_id}")
        seen_ids.add(entry.instance_id)

        split_diff_counts[entry.split][entry.difficulty] += 1
        split_repos[entry.split][entry.repo] += 1
        source_counts[entry.source] += 1
        if entry.no_regression_tests:
            no_reg_counts[entry.split] += 1
        if entry.difficulty == Difficulty.HARD and entry.patch_stats.files_changed >= 2:
            multifile_hard_counts[entry.split] += 1

        if entry.split == "heldout":
            heldout_repos.add(entry.repo)
            if entry.source != "swe_bench_verified":
                raise ValueError(f"heldout entry {entry.instance_id} must come from verified")
            if not entry.needs_docker:
                raise ValueError(f"heldout entry {entry.instance_id} must require Docker")
        else:
            gym_repos.add(entry.repo)
            if entry.repo not in manifest.selected_swe_gym_repos:
                raise ValueError(f"Unexpected SWE-Gym repo {entry.repo} for {entry.instance_id}")
            if entry.source not in ("swe_gym", "swe_gym_lite"):
                raise ValueError(f"Non-heldout entry {entry.instance_id} must come from SWE-Gym")
            expected_docker = entry.split != "sft_synthetic"
            if entry.needs_docker != expected_docker:
                raise ValueError(f"needs_docker mismatch on {entry.instance_id}")

        if entry.needs_docker:
            assert entry.image_tag is not None
            if entry.image_tag in seen_images:
                raise ValueError(f"Duplicate Docker image tag: {entry.image_tag}")
            seen_images.add(entry.image_tag)

        for subset in entry.subsets:
            parent_split, _ = SUBSET_QUOTAS[subset]
            if entry.split != parent_split:
                raise ValueError(
                    f"Subset {subset} entry {entry.instance_id} belongs to {entry.split}, "
                    f"expected {parent_split}"
                )
            subset_diff_counts[subset][entry.difficulty] += 1

    # Verify smoke_6 ⊂ sft_real_50
    for entry in entries:
        if "smoke_6" in entry.subsets and "sft_real_50" not in entry.subsets:
            raise ValueError(f"smoke_6 entry {entry.instance_id} must be contained in sft_real_50")

    repo_overlap = gym_repos & heldout_repos
    if repo_overlap:
        raise ValueError(f"Repository overlap between SWE-Gym and heldout: {sorted(repo_overlap)}")

    for split_name, expected in SPLIT_QUOTAS.items():
        actual = {d: split_diff_counts[split_name][d] for d in Difficulty}
        if actual != expected:
            raise ValueError(f"Split {split_name} quota mismatch: actual={actual} != {expected}")

    for subset_name, (_, expected) in SUBSET_QUOTAS.items():
        actual = {d: subset_diff_counts[subset_name][d] for d in Difficulty}
        if actual != expected:
            raise ValueError(f"Subset {subset_name} quota mismatch: actual={actual} != {expected}")

    docker_count = sum(1 for entry in entries if entry.needs_docker)
    if docker_count != 150:
        raise ValueError(f"Expected 150 Docker-requiring tasks, got {docker_count}")

    return {
        "total_tasks": len(entries),
        "docker_tasks": docker_count,
        "non_docker_tasks": len(entries) - docker_count,
        "zero_instance_overlap": True,
        "zero_repo_overlap": True,
        "by_split": {
            split_name: {
                "total": sum(split_diff_counts[split_name].values()),
                "easy": split_diff_counts[split_name][Difficulty.EASY],
                "medium": split_diff_counts[split_name][Difficulty.MEDIUM],
                "hard": split_diff_counts[split_name][Difficulty.HARD],
                "multifile_hard": multifile_hard_counts[split_name],
                "no_regression_tests": no_reg_counts[split_name],
                "repos": dict(sorted(split_repos[split_name].items())),
            }
            for split_name in ("train", "dev", "sft_synthetic", "heldout")
        },
        "by_subset": {
            subset_name: {
                "total": sum(subset_diff_counts[subset_name].values()),
                "easy": subset_diff_counts[subset_name][Difficulty.EASY],
                "medium": subset_diff_counts[subset_name][Difficulty.MEDIUM],
                "hard": subset_diff_counts[subset_name][Difficulty.HARD],
            }
            for subset_name in ("smoke_6", "sft_real_50", "api_transfer_10")
        },
        "by_source": dict(sorted(source_counts.items())),
    }


def materialize_from_manifest(
    manifest: FrozenManifest,
    *,
    swe_gym_rows: Sequence[Mapping[str, object]],
    swe_bench_verified_rows: Sequence[Mapping[str, object]],
) -> tuple[list[PublicTaskSpec], list[TaskSpec], dict[str, dict[str, object]]]:
    """Deterministically materialize public and host-only datasets from a frozen manifest."""
    verify_frozen_manifest(manifest)
    gym_index = {str(r["instance_id"]): r for r in swe_gym_rows}
    ver_index = {str(r["instance_id"]): r for r in swe_bench_verified_rows}

    public_tasks: list[PublicTaskSpec] = []
    grader_tasks: list[TaskSpec] = []
    grader_extras: dict[str, dict[str, object]] = {}

    for entry in manifest.entries:
        index = ver_index if entry.source == "swe_bench_verified" else gym_index
        if entry.instance_id not in index:
            raise ValueError(f"Frozen entry {entry.instance_id} not found in raw {entry.source}")
        row = index[entry.instance_id]
        if str(row["repo"]) != entry.repo or str(row["base_commit"]) != entry.base_commit:
            raise ValueError(
                f"Metadata drift for {entry.instance_id}: raw row does not match frozen manifest"
            )
        f2p = parse_test_list(row.get("FAIL_TO_PASS"))
        p2p = parse_test_list(row.get("PASS_TO_PASS"))
        if len(f2p) != entry.f2p_count or len(p2p) != entry.p2p_count:
            raise ValueError(f"Test count drift for {entry.instance_id}")

        task = TaskSpec(
            instance_id=entry.instance_id,
            repo=entry.repo,
            base_commit=entry.base_commit,
            problem_statement=str(row["problem_statement"]).strip(),
            split=entry.split,
            source=entry.source,
            image_tag=entry.image_tag,
            difficulty=entry.difficulty,
            difficulty_basis=entry.difficulty_basis,
            reference_patch=str(row["patch"]),
            fail_to_pass=f2p,
            pass_to_pass=p2p,
        )
        grader_tasks.append(task)
        public_tasks.append(task.public_view())
        grader_extras[entry.instance_id] = {
            "instance_id": entry.instance_id,
            "split": entry.split,
            "source": entry.source,
            "repo": entry.repo,
            "version": entry.version,
            "base_commit": entry.base_commit,
            "image_tag": entry.image_tag,
            "test_patch": str(row.get("test_patch") or ""),
            "eval_script": str(row.get("eval_script") or ""),
            "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
            "log_parser": str(row.get("log_parser") or ""),
        }
    return public_tasks, grader_tasks, grader_extras


def write_prepared_artifacts(
    manifest: FrozenManifest,
    public_tasks: Sequence[PublicTaskSpec],
    grader_tasks: Sequence[TaskSpec],
    grader_extras: Mapping[str, Mapping[str, object]],
    *,
    prepared_dir: Path,
    grader_dir: Path,
) -> dict[str, str]:
    """Write strictly separated public prompt specs and host-only grader assets."""
    prepared_dir.mkdir(parents=True, exist_ok=True)
    grader_dir.mkdir(parents=True, exist_ok=True)

    entry_by_id = {entry.instance_id: entry for entry in manifest.entries}
    pub_by_split: dict[str, list[PublicTaskSpec]] = defaultdict(list)
    grader_by_split: dict[str, list[TaskSpec]] = defaultdict(list)
    for pub, full in zip(public_tasks, grader_tasks, strict=True):
        entry = entry_by_id[pub.instance_id]
        pub_by_split[entry.split].append(pub)
        grader_by_split[entry.split].append(full)
        for subset in entry.subsets:
            pub_by_split[subset].append(pub)
            grader_by_split[subset].append(full)

    digests: dict[str, str] = {}

    def _dump_jsonl(path: Path, lines: Iterable[str]) -> str:
        content = "".join(f"{line}\n" for line in lines)
        path.write_text(content, encoding="utf-8")
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    digests["prepared/public_all.jsonl"] = _dump_jsonl(
        prepared_dir / "public_all.jsonl",
        (task.model_dump_json() for task in public_tasks),
    )
    digests["grader/tasks_all.jsonl"] = _dump_jsonl(
        grader_dir / "tasks_all.jsonl",
        (task.model_dump_json() for task in grader_tasks),
    )
    digests["grader/test_patches.jsonl"] = _dump_jsonl(
        grader_dir / "test_patches.jsonl",
        (
            json.dumps(grader_extras[entry.instance_id], ensure_ascii=False)
            for entry in manifest.entries
        ),
    )

    for group_name in sorted(pub_by_split):
        digests[f"prepared/public_{group_name}.jsonl"] = _dump_jsonl(
            prepared_dir / f"public_{group_name}.jsonl",
            (task.model_dump_json() for task in pub_by_split[group_name]),
        )
        digests[f"grader/tasks_{group_name}.jsonl"] = _dump_jsonl(
            grader_dir / f"tasks_{group_name}.jsonl",
            (task.model_dump_json() for task in grader_by_split[group_name]),
        )
    return digests


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a UTF-8 JSONL file into a list of dicts (splitting strictly on LF)."""
    with path.open(encoding="utf-8", newline="\n") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_public_jsonl_no_leakage(path: Path) -> int:
    """Validate that every row in a public JSONL contains strictly PublicTaskSpec fields."""
    count = 0
    with path.open(encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if not line.strip():
                continue
            PublicTaskSpec.model_validate_json(line)
            count += 1
    return count
