import hashlib
import json

import pytest

from copatch_rl.data.ingest import ingest


def batch(source="mbpp"):
    if source in {"mbpp", "mbppplus"}:
        rows = [
            {
                "task_id": i,
                "text": "Return the number of items.",
                "prompt": "Return the number of items.",
                "code": "SECRET_REFERENCE",
                "test_list": ["SECRET_TEST"],
            }
            for i in (11, 12)
        ]
    else:
        rows = [
            {
                "instance_id": f"issue-{i}",
                "repo": "demo/repo",
                "problem_statement": "Handle empty input.",
                "patch": "SECRET_PATCH",
                "FAIL_TO_PASS": ["test_fix"],
                "PASS_TO_PASS": ["test_keep"],
                **(
                    {"image_name": "private-image"}
                    if source == "swe-smith"
                    else {"base_commit": "abc"}
                ),
            }
            for i in (1, 2)
        ]
    host = {
        str(r.get("task_id", r.get("instance_id"))): dict(
            split="test",
            task_family="family",
            difficulty="easy",
            entrypoint="solution:answer",
            allowed_files=["solution.py"],
            initial_snapshot="host-snapshot",
            public_suite_id="public-suite",
            private_suite_id="private-suite",
            budget=dict(
                max_main_steps=8,
                max_sub_calls=4,
                max_public_tests=2,
                max_code_revisions=2,
                max_generated_tokens=6000,
                wall_time_seconds=180,
            ),
            description_reviewed=True,
            audit_status="approved",
        )
        for r in rows
    }
    return rows, host


def convert(source="mbpp", **kwargs):
    rows, host = batch(source)
    return ingest(
        source,
        rows,
        revision="synthetic-v1",
        license_id="synthetic-license",
        known_revisions={source: {"synthetic-v1"}},
        metadata=host,
        **kwargs,
    )


@pytest.mark.parametrize("fault", ["missing", "type", "empty", "answer", "patch", "direction"])
def test_bad_rows(fault):
    rows, host = batch("swe-smith")
    if fault == "missing":
        del rows[0]["patch"]
    elif fault == "type":
        rows[0]["PASS_TO_PASS"] = 42
    elif fault == "empty":
        rows[0]["problem_statement"] = " "
    elif fault == "answer":
        rows[0]["problem_statement"] = "Reference answer: SECRET_PATCH"
    elif fault == "patch":
        rows[0]["problem_statement"] = "diff --git a/x b/x"
    else:
        rows[0]["patch_direction"] = "repair"
    with pytest.raises(ValueError):
        ingest(
            "swe-smith",
            rows,
            revision="synthetic-v1",
            license_id="MIT",
            known_revisions={"swe-smith": {"synthetic-v1"}},
            metadata=host,
        )


def test_unknown_revision_and_duplicate():
    rows, host = batch()
    with pytest.raises(ValueError):
        ingest("mbpp", rows, revision="unknown", license_id="x", known_revisions={}, metadata=host)
    with pytest.raises(ValueError):
        ingest(
            "mbpp",
            rows + rows[:1],
            revision="v",
            license_id="x",
            known_revisions={"mbpp": {"v"}},
            metadata=host,
        )


def test_gym_formal_rejected():
    with pytest.raises(ValueError):
        convert("swe-gym", formal=True)


@pytest.mark.parametrize("source", ["mbpp", "mbppplus", "swe-smith", "swe-gym"])
def test_deterministic_and_separated(source):
    result = convert(source)
    assert result == convert(source)
    manifest = json.loads(result.public_manifest)
    assert all(
        set(r) == {"task_id", "source", "revision", "license", "split", "hash"} for r in manifest
    )
    assert b"SECRET" not in result.public_manifest
    private = json.loads(result.private_index)
    assert "SECRET" in result.private_index.decode()
    for spec in result.tasks:
        assert "SECRET" not in spec.public_view().model_dump_json()
    if source == "swe-smith":
        assert private[0]["recovery"]["commit_status"] == "unresolved"
        assert private[0]["recovery"]["commit"] is None
        assert private[0]["patch_direction"] == "inject_defect"
    if source == "swe-gym":
        assert private[0]["audit_status"] == "pending"


def test_mbpp_link():
    a = json.loads(convert("mbpp").private_index)
    b = json.loads(convert("mbppplus").private_index)
    assert a[0]["original_task_id"] == b[0]["original_task_id"] == "11"


@pytest.mark.parametrize(
    "field,value", [("task_id", True), ("code", 7), ("test_list", 9), ("text", "")]
)
def test_mbpp_types(field, value):
    rows, host = batch()
    rows[0][field] = value
    with pytest.raises(ValueError):
        ingest(
            "mbpp",
            rows,
            revision="v",
            license_id="x",
            known_revisions={"mbpp": {"v"}},
            metadata=host,
        )


def test_order_and_secret_hash():
    rows, host = batch()
    kwargs = dict(revision="v", license_id="x", known_revisions={"mbpp": {"v"}}, metadata=host)
    first = ingest("mbpp", rows, **kwargs)
    assert first == ingest("mbpp", list(reversed(rows)), **kwargs)
    rows[0]["code"] = "DIFFERENT_PRIVATE_REFERENCE"
    second = ingest("mbpp", rows, **kwargs)
    assert first.public_manifest == second.public_manifest
    assert first.private_index != second.private_index


def test_prefixed_mbppplus_id():
    rows, host = batch("mbppplus")
    rows[0]["task_id"] = "Mbpp/11"
    host["Mbpp/11"] = host.pop("11")
    result = ingest(
        "mbppplus",
        rows,
        revision="v",
        license_id="x",
        known_revisions={"mbppplus": {"v"}},
        metadata=host,
    )
    assert json.loads(result.private_index)[0]["original_task_id"] == "11"


def test_unreviewed_description():
    rows, host = batch()
    host["11"]["description_reviewed"] = False
    with pytest.raises(ValueError):
        ingest(
            "mbpp",
            rows,
            revision="v",
            license_id="x",
            known_revisions={"mbpp": {"v"}},
            metadata=host,
        )


def reviewed_code_batch():
    rows, host = batch("swe-smith")
    # SWE-smith public problem statements can quote the defective code, not its repair.
    description = "\n修复以下公开缺陷代码：\r\n```python\r\ndef answer(x): return 1\r\n```\r\n"
    rows[0]["problem_statement"] = description
    host["issue-1"]["description_code_review"] = {
        "description_sha256": "sha256:" + hashlib.sha256(description.encode("utf-8")).hexdigest(),
        "reviewer": "host-reviewer-private",
        "reason": "Checked public defect context; no reference repair or hidden tests.",
    }
    return rows, host


def ingest_reviewed(rows, host):
    return ingest(
        "swe-smith",
        rows,
        revision="synthetic-v1",
        license_id="synthetic-license",
        known_revisions={"swe-smith": {"synthetic-v1"}},
        metadata=host,
    )


def test_reviewed_public_defect_code_is_preserved_and_review_stays_private():
    rows, host = reviewed_code_batch()
    result = ingest_reviewed(rows, host)
    private = json.loads(result.private_index)[0]
    description = rows[0]["problem_statement"]
    assert result.tasks[0].public_view().description.encode("utf-8") == description.encode("utf-8")
    assert private["raw"]["problem_statement"] == private["task"]["description"] == description
    assert private["description_code_review"] == host["issue-1"]["description_code_review"]
    assert private["patch_direction"] == "inject_defect"
    for public in (
        result.public_manifest.decode(),
        result.tasks[0].public_view().model_dump_json(),
    ):
        assert "description_code_review" not in public
        assert "host-reviewer-private" not in public
    host["issue-1"]["description_code_review"]["reason"] = "Second host review of the same text."
    reviewed_again = ingest_reviewed(rows, host)
    assert result.public_manifest == reviewed_again.public_manifest
    assert result.private_index != reviewed_again.private_index


@pytest.mark.parametrize(
    "fault",
    ["missing", "raw_only", "type", "hash", "reviewer", "reason", "changed", "unreviewed"],
)
def test_public_code_requires_current_host_review(fault):
    rows, host = reviewed_code_batch()
    metadata = host["issue-1"]
    review = metadata["description_code_review"]
    if fault == "missing":
        del metadata["description_code_review"]
    elif fault == "raw_only":
        rows[0]["description_code_review"] = metadata.pop("description_code_review")
    elif fault == "type":
        metadata["description_code_review"] = True
    elif fault == "hash":
        review["description_sha256"] = "sha256:" + "0" * 64
    elif fault in {"reviewer", "reason"}:
        review[fault] = " "
    elif fault == "changed":
        rows[0]["problem_statement"] += " "
    else:
        metadata["description_reviewed"] = False
    with pytest.raises(ValueError):
        ingest_reviewed(rows, host)


@pytest.mark.parametrize(
    "leak",
    [
        "diff --git a/solution.py b/solution.py",
        "@@ -1 +1 @@",
        "reference answer: use x + 1",
        "reference implementation: use x + 1",
        "参考答案：返回 x + 1",
        "答案：返回 x + 1",
        "def answer(x): return x + 1",
        "assert answer(1) == 2",
    ],
)
def test_public_code_review_cannot_override_answer_or_test_rejection(leak):
    rows, host = reviewed_code_batch()
    rows[0]["code"] = "def answer(x): return x + 1"
    rows[0]["test_list"] = ["assert answer(1) == 2"]
    rows[0]["problem_statement"] += leak
    host["issue-1"]["description_code_review"]["description_sha256"] = (
        "sha256:" + hashlib.sha256(rows[0]["problem_statement"].encode("utf-8")).hexdigest()
    )
    with pytest.raises(ValueError, match="leakage review|answer or test"):
        ingest_reviewed(rows, host)
