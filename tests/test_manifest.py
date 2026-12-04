"""Tests for Stage 0 frozen manifest generation, verification, and public/private isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from copatch_rl.cli import main as cli_main
from copatch_rl.contracts import Difficulty, PublicTaskSpec
from copatch_rl.manifest import (
    DEFAULT_SWE_GYM_REPOS,
    DatasetSourceRecord,
    FrozenManifest,
    build_stage0_manifest,
    classify_swe_bench_difficulty,
    classify_swe_gym_difficulty,
    materialize_from_manifest,
    parse_patch_stats,
    read_jsonl,
    swe_bench_verified_image_tag,
    swe_gym_image_tag,
    verify_frozen_manifest,
    verify_public_jsonl_no_leakage,
    write_prepared_artifacts,
)


def _make_patch(num_files: int, effective_lines: int) -> str:
    blocks: list[str] = []
    remaining = effective_lines
    for idx in range(num_files):
        take = remaining if idx == num_files - 1 else max(1, remaining // (num_files - idx))
        remaining -= take
        adds = (take + 1) // 2
        dels = take - adds
        lines = [
            f"diff --git a/pkg/mod_{idx}.py b/pkg/mod_{idx}.py",
            f"--- a/pkg/mod_{idx}.py",
            f"+++ b/pkg/mod_{idx}.py",
            "@@ -1,1 +1,1 @@",
        ]
        lines.extend(f"+new_line_{j}" for j in range(adds))
        lines.extend(f"-old_line_{j}" for j in range(dels))
        blocks.append("\n".join(lines))
    return "\n".join(blocks) + "\n"


def _build_synthetic_datasets() -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[DatasetSourceRecord],
]:
    gym_rows: list[dict[str, object]] = []
    lite_rows: list[dict[str, object]] = []

    for r_idx, repo in enumerate(DEFAULT_SWE_GYM_REPOS):
        slug = repo.replace("/", "__")
        # 18 Easy (15 in Lite), 18 Medium (6 in Lite), 12 Hard (all 3+ files in Full)
        for i in range(18):
            iid = f"{slug}-e{i}"
            row = {
                "instance_id": iid,
                "repo": repo,
                "version": "1.0",
                "base_commit": f"{r_idx:02x}e{i:05x}" * 5,
                "problem_statement": f"Fix easy bug {iid}\u2028with unicode line sep.",
                "patch": _make_patch(1, 8),
                "test_patch": _make_patch(1, 4),
                "FAIL_TO_PASS": [f"tests/test_e{i}.py::test_fix"],
                "PASS_TO_PASS": [] if i == 0 else [f"tests/test_e{i}.py::test_reg"],
            }
            gym_rows.append(row)
            if i < 15:
                lite_rows.append(row)

        for i in range(18):
            iid = f"{slug}-m{i}"
            files = 1 if i < 12 else 2
            lines = 24 if files == 1 else 30
            row = {
                "instance_id": iid,
                "repo": repo,
                "version": "1.0",
                "base_commit": f"{r_idx:02x}a{i:05x}" * 5,
                "problem_statement": f"Fix medium bug {iid}",
                "patch": _make_patch(files, lines),
                "test_patch": _make_patch(1, 6),
                "FAIL_TO_PASS": [f"tests/test_m{i}.py::test_fix"],
                "PASS_TO_PASS": [f"tests/test_m{i}.py::test_reg"],
            }
            gym_rows.append(row)
            if i < 6:
                lite_rows.append(row)

        for i in range(12):
            iid = f"{slug}-h{i}"
            files = 3 if i < 10 else 1
            lines = 60
            row = {
                "instance_id": iid,
                "repo": repo,
                "version": "1.0",
                "base_commit": f"{r_idx:02x}f{i:05x}" * 5,
                "problem_statement": f"Fix hard bug {iid}",
                "patch": _make_patch(files, lines),
                "test_patch": _make_patch(1, 10),
                "FAIL_TO_PASS": [f"tests/test_h{i}.py::test_fix"],
                "PASS_TO_PASS": [f"tests/test_h{i}.py::test_reg"],
            }
            gym_rows.append(row)

    ver_repos = ("django/django", "sympy/sympy", "pytest-dev/pytest", "sphinx-doc/sphinx")
    ver_rows: list[dict[str, object]] = []
    for r_idx, repo in enumerate(ver_repos):
        slug = repo.replace("/", "__")
        label_counts = [
            ("<15 min fix", 8),
            ("15 min - 1 hour", 8),
            ("1-4 hours", 4),
            (">4 hours", 1 if r_idx == 0 else 0),
        ]
        idx = 0
        for label, count in label_counts:
            for _ in range(count):
                iid = f"{slug}-{1000 + idx}"
                img_slug = iid.lower().replace("__", "_1776_")
                ver_rows.append(
                    {
                        "instance_id": iid,
                        "repo": repo,
                        "version": "4.1",
                        "base_commit": f"b{r_idx}{idx:06x}" * 5,
                        "problem_statement": f"Verified issue {iid}",
                        "patch": _make_patch(2, 20),
                        "test_patch": _make_patch(1, 5),
                        "difficulty": label,
                        "image": f"swebench/sweb.eval.x86_64.{img_slug}:latest",
                        "FAIL_TO_PASS": json.dumps([f"tests/test_{idx}.py::test_f2p"]),
                        "PASS_TO_PASS": json.dumps([f"tests/test_{idx}.py::test_p2p"]),
                    }
                )
                idx += 1

    sources = [
        DatasetSourceRecord(
            name="swe_gym",
            repo_id="SWE-Gym/SWE-Gym",
            revision="rev-gym",
            filename="data/train-00000-of-00001.parquet",
            raw_sha256="a" * 64,
            raw_bytes=1024,
            row_count=len(gym_rows),
            download_command="huggingface-cli download SWE-Gym/SWE-Gym",
        ),
        DatasetSourceRecord(
            name="swe_gym_lite",
            repo_id="SWE-Gym/SWE-Gym-Lite",
            revision="rev-lite",
            filename="data/train-00000-of-00001.parquet",
            raw_sha256="b" * 64,
            raw_bytes=512,
            row_count=len(lite_rows),
            download_command="huggingface-cli download SWE-Gym/SWE-Gym-Lite",
        ),
        DatasetSourceRecord(
            name="swe_bench_verified",
            repo_id="SWE-bench/SWE-bench_Verified",
            revision="rev-ver",
            filename="data/test-00000-of-00001.parquet",
            raw_sha256="c" * 64,
            raw_bytes=768,
            row_count=len(ver_rows),
            download_command="huggingface-cli download SWE-bench/SWE-bench_Verified",
        ),
    ]
    return gym_rows, lite_rows, ver_rows, sources


def test_parse_patch_stats_and_swe_gym_difficulty_boundaries() -> None:
    st_e = parse_patch_stats(_make_patch(1, 15))
    assert st_e.files_changed == 1 and st_e.effective_lines == 15
    assert classify_swe_gym_difficulty(st_e) == Difficulty.EASY

    st_m1 = parse_patch_stats(_make_patch(1, 16))
    assert classify_swe_gym_difficulty(st_m1) == Difficulty.MEDIUM

    st_m2 = parse_patch_stats(_make_patch(2, 50))
    assert classify_swe_gym_difficulty(st_m2) == Difficulty.MEDIUM

    st_h1 = parse_patch_stats(_make_patch(2, 51))
    assert classify_swe_gym_difficulty(st_h1) == Difficulty.HARD

    st_h2 = parse_patch_stats(_make_patch(3, 3))
    assert classify_swe_gym_difficulty(st_h2) == Difficulty.HARD

    with pytest.raises(ValueError, match="at least one file"):
        classify_swe_gym_difficulty(parse_patch_stats(""))


def test_classify_swe_bench_difficulty_and_image_tags() -> None:
    assert classify_swe_bench_difficulty("<15 min fix") == Difficulty.EASY
    assert classify_swe_bench_difficulty("15 min - 1 hour") == Difficulty.MEDIUM
    assert classify_swe_bench_difficulty("1-4 hours") == Difficulty.HARD
    assert classify_swe_bench_difficulty(">4 hours") == Difficulty.HARD
    with pytest.raises(ValueError, match="Unknown SWE-bench Verified"):
        classify_swe_bench_difficulty("unknown")

    assert (
        swe_gym_image_tag("Project-MONAI__MONAI-3837")
        == "xingyaoww/sweb.eval.x86_64.project-monai_s_monai-3837:latest"
    )
    assert (
        swe_bench_verified_image_tag({"instance_id": "Django__Django-123"})
        == "swebench/sweb.eval.x86_64.django_1776_django-123:latest"
    )
    assert (
        swe_bench_verified_image_tag({"instance_id": "a__b-1", "image": "custom/img:v1"})
        == "custom/img:v1"
    )


def test_build_materialize_and_verify_manifest_roundtrip(tmp_path: Path) -> None:
    gym_rows, lite_rows, ver_rows, sources = _build_synthetic_datasets()

    m1, pub1, grad1, ext1 = build_stage0_manifest(
        swe_gym_rows=gym_rows,
        swe_gym_lite_rows=lite_rows,
        swe_bench_verified_rows=ver_rows,
        sources=sources,
        seed=20260401,
    )
    m2, _, _, _ = build_stage0_manifest(
        swe_gym_rows=gym_rows,
        swe_gym_lite_rows=lite_rows,
        swe_bench_verified_rows=ver_rows,
        sources=sources,
        seed=20260401,
    )
    assert m1.model_dump_json() == m2.model_dump_json()

    summary = verify_frozen_manifest(m1)
    assert summary["total_tasks"] == 250
    assert summary["docker_tasks"] == 150
    assert summary["non_docker_tasks"] == 100
    assert summary["zero_instance_overlap"] is True
    assert summary["zero_repo_overlap"] is True
    assert summary["by_split"]["train"]["multifile_hard"] == 20  # type: ignore[index]
    assert summary["by_split"]["dev"]["multifile_hard"] == 4  # type: ignore[index]
    assert summary["by_split"]["sft_synthetic"]["multifile_hard"] == 20  # type: ignore[index]

    # Easy splits should come 100% from Lite when Lite has enough candidates.
    easy_gym = [e for e in m1.entries if e.split != "heldout" and e.difficulty == Difficulty.EASY]
    assert len(easy_gym) == 78
    assert all(e.source == "swe_gym_lite" for e in easy_gym)

    prepared_dir = tmp_path / "prepared"
    grader_dir = tmp_path / "grader"
    write_prepared_artifacts(
        m1,
        pub1,
        grad1,
        ext1,
        prepared_dir=prepared_dir,
        grader_dir=grader_dir,
    )

    # Verify LF-only JSONL reading handles U+2028 inside problem_statement & enforces zero leakage.
    assert verify_public_jsonl_no_leakage(prepared_dir / "public_all.jsonl") == 250
    assert verify_public_jsonl_no_leakage(prepared_dir / "public_smoke_6.jsonl") == 6
    assert verify_public_jsonl_no_leakage(prepared_dir / "public_api_transfer_10.jsonl") == 10

    raw_public_rows = read_jsonl(prepared_dir / "public_all.jsonl")
    assert len(raw_public_rows) == 250
    allowed_keys = set(PublicTaskSpec.model_fields)
    for row in raw_public_rows:
        assert set(row.keys()) == allowed_keys

    # Injecting a private field into a public JSONL must fail validation.
    leaked = tmp_path / "leaked.jsonl"
    bad_row = dict(raw_public_rows[0])
    bad_row["difficulty"] = "easy"
    leaked.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        verify_public_jsonl_no_leakage(leaked)

    # Materializing from frozen manifest reproduces exact public & grader records.
    pub_re, grad_re, _ = materialize_from_manifest(
        m1,
        swe_gym_rows=gym_rows,
        swe_bench_verified_rows=ver_rows,
    )
    assert [p.model_dump() for p in pub_re] == [p.model_dump() for p in pub1]
    assert [g.model_dump() for g in grad_re] == [g.model_dump() for g in grad1]

    # Drift in base_commit must be rejected loudly.
    tampered_gym = [dict(r) for r in gym_rows]
    target_id = next(e.instance_id for e in m1.entries if e.split == "train")
    for row in tampered_gym:
        if row["instance_id"] == target_id:
            row["base_commit"] = "deadbeef"
    with pytest.raises(ValueError, match="Metadata drift"):
        materialize_from_manifest(
            m1,
            swe_gym_rows=tampered_gym,
            swe_bench_verified_rows=ver_rows,
        )


def test_verify_frozen_manifest_rejects_overlap_and_bad_subset() -> None:
    gym_rows, lite_rows, ver_rows, sources = _build_synthetic_datasets()
    manifest, _, _, _ = build_stage0_manifest(
        swe_gym_rows=gym_rows,
        swe_gym_lite_rows=lite_rows,
        swe_bench_verified_rows=ver_rows,
        sources=sources,
        seed=7,
    )

    # Duplicate instance_id across splits must fail.
    entries = list(manifest.entries)
    entries[1] = entries[1].model_copy(update={"instance_id": entries[0].instance_id})
    bad_dup = manifest.model_copy(update={"entries": tuple(entries)})
    with pytest.raises(ValueError, match="Duplicate instance_id"):
        verify_frozen_manifest(bad_dup)

    # smoke_6 outside sft_real_50 must fail.
    entries2 = list(manifest.entries)
    for idx, entry in enumerate(entries2):
        if "smoke_6" in entry.subsets:
            entries2[idx] = entry.model_copy(update={"subsets": ("smoke_6",)})
            break
    bad_subset = manifest.model_copy(update={"entries": tuple(entries2)})
    with pytest.raises(ValueError, match="contained in sft_real_50"):
        verify_frozen_manifest(bad_subset)


def test_committed_stage0_manifest_passes_all_gates(capsys: pytest.CaptureFixture[str]) -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "manifests" / "stage0_manifest.json"
    if not manifest_path.exists():
        pytest.skip("stage0_manifest.json not yet generated")

    raw_text = manifest_path.read_text(encoding="utf-8")
    # Ensure zero hidden test patches or raw problem statements leaked into the Git manifest.
    assert "reference_patch" not in raw_text
    assert "test_patch" not in raw_text
    assert "problem_statement" not in raw_text

    manifest = FrozenManifest.model_validate_json(raw_text)
    summary = verify_frozen_manifest(manifest)
    assert summary["total_tasks"] == 250
    assert summary["docker_tasks"] == 150
    assert summary["zero_instance_overlap"] is True
    assert summary["zero_repo_overlap"] is True
    assert len(manifest.sources) == 3
    assert manifest.docker_disk_audit is not None
    assert manifest.docker_disk_audit.checked_images == 150
    assert manifest.docker_disk_audit.available_images == 150
    assert manifest.docker_disk_audit.missing_images == ()

    rc = cli_main(["verify-manifest", "--manifest", str(manifest_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["total_tasks"] == 250
