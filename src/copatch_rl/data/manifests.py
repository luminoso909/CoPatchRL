"""Offline manifests for tasks, accepted SFT decisions and recorded GRPO rollouts.

Manifests describe provenance and immutable payloads, not permission to train on
them. GRPO consumers must sample fresh trajectories from their current policy.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from copatch_rl.contracts import EpisodeRecord, TaskSpec, Trajectory
from copatch_rl.execution.workspace import _checked, _relative

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(strict=True, ge=0)]


class FileReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: Text
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ManifestFile(FileReference):
    rows: Count


class AssetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    kind: Literal["task", "sft", "grpo"]
    source: Text
    revision: Text
    license_id: Text
    provenance: Literal["synthetic", "real"]
    split: Literal["train", "dev", "test", "smoke"]
    files: tuple[ManifestFile, ...] = Field(min_length=1)
    task_count: Count
    trajectory_count: Count
    decision_count: Count
    valid_main_tokens: Count
    accepted_decisions: Count = 0
    rejected_decisions: Count = 0
    task_manifest: FileReference | None = None


class SFTReview(BaseModel):
    """Host acceptance decision; model identity always comes from the source event."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    acceptance: Literal["accepted", "rejected"]
    reason: Text


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            raise ValueError("blank JSONL row")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSONL row must be an object")
        rows.append(row)
    return rows


def _execution_matches_asset(synthetic: object, provenance: str) -> bool:
    # Synthetic tasks may use an actual local model. Real assets cannot hide mocks.
    return type(synthetic) is bool and (provenance == "synthetic" or not synthetic)


def extract_sft_decisions(
    directory: Path,
    event_file: str,
    *,
    reviews: Mapping[str, SFTReview],
    split: Literal["train", "dev", "test", "smoke"],
    provenance: Literal["synthetic", "real"],
) -> list[dict]:
    """Extract native Main sequences without changing or reconstructing source events.

    Every Main action needs an explicit host review. Missing native generation or
    registered Teacher/tokenizer identity cannot be repaired by this exporter.
    Paths in returned rows are relative to ``directory``, where JSONL is saved.
    """
    if split not in {"train", "dev", "test", "smoke"} or provenance not in {"synthetic", "real"}:
        raise ValueError("unknown SFT split or asset provenance")
    base = _checked(Path(directory).absolute())
    relative = _relative(event_file)
    source = _checked(base / relative)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    rows, seen = [], set()
    for event in read_rows(source):
        payload = event.get("payload", event)
        if event.get("kind") != "action" or payload.get("role") != "main":
            continue
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            raise ValueError("unique Main action IDs required")
        seen.add(event_id)
        if event_id not in reviews:
            raise ValueError("every Main action requires an explicit review")
        review = SFTReview.model_validate(reviews[event_id])
        generation = payload.get("main_generation")
        if not isinstance(generation, dict):
            raise ValueError("native Main generation required for SFT export")
        row = {
            "schema_version": 1,
            "task_id": payload.get("task_id"),
            "episode_id": event.get("episode_id"),
            "split": split,
            "role": "main",
            "event_file": relative,
            "event_sha256": digest,
            "event_id": event_id,
            "acceptance": review.acceptance,
            "acceptance_reason": review.reason,
            "provenance": provenance,
            **{
                key: payload.get(key)
                for key in (
                    "teacher_model_id",
                    "teacher_revision",
                    "tokenizer_revision",
                    "policy_version",
                )
            },
            **{
                key: generation.get(key)
                for key in ("main_step", "input_ids", "generated_ids", "loss_mask")
            },
        }
        _verify_sft_event(row, base, provenance)
        rows.append(row)
    if not rows or set(reviews) != seen:
        raise ValueError("reviews must exactly identify the recorded Main actions")
    _counts("sft", rows, split)
    return rows


def _counts(kind: str, rows: list[dict], split: str) -> dict[str, int]:
    tasks, episodes, decisions = set(), set(), set()
    valid_tokens = 0
    accepted = rejected = 0
    for row in rows:
        if kind == "grpo":
            trajectory = Trajectory.model_validate(row["trajectory"])
            episode = trajectory.episode
            task_id = episode.task_id
            if episode.episode_id in episodes:
                raise ValueError("duplicate rollout episode")
            episodes.add(episode.episode_id)
            for generation in trajectory.main_generations:
                key = (episode.episode_id, generation.main_step)
                if key in decisions:
                    raise ValueError("duplicate Main decision")
                decisions.add(key)
                valid_tokens += sum(generation.loss_mask)
        else:
            task_id = row.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("every asset row needs a task_id")
            if row.get("split", split) != split:
                raise ValueError("row split differs from its manifest")
            if kind == "sft":
                episode_id = row.get("episode_id")
                step = row.get("main_step")
                if (
                    not isinstance(episode_id, str)
                    or not episode_id
                    or type(step) is not int
                    or step < 0
                ):
                    raise ValueError("SFT decision identity required")
                if row.get("role") != "main":
                    raise ValueError("only Main decisions belong in SFT")
                key = (episode_id, step)
                if key in decisions:
                    raise ValueError("duplicate Main decision")
                decisions.add(key)
                episodes.add(episode_id)
                tokens, mask = row.get("generated_ids"), row.get("loss_mask")
                inputs = row.get("input_ids")
                if (
                    not isinstance(inputs, list)
                    or not inputs
                    or not isinstance(tokens, list)
                    or not tokens
                    or not isinstance(mask, list)
                    or len(mask) != len(tokens)
                    or any(type(x) is not int or x < 0 for x in inputs + tokens)
                    or any(type(x) is not bool for x in mask)
                ):
                    raise ValueError("unaligned SFT token/mask fields")
                if row.get("acceptance") == "accepted":
                    accepted += 1
                    valid_tokens += sum(mask)
                elif row.get("acceptance") == "rejected":
                    rejected += 1
                else:
                    raise ValueError("SFT acceptance decision required")
            elif task_id in tasks:
                raise ValueError("duplicate task row")
        tasks.add(task_id)
    return dict(
        task_count=len(tasks),
        trajectory_count=len(episodes),
        decision_count=len(decisions),
        valid_main_tokens=valid_tokens,
        accepted_decisions=accepted,
        rejected_decisions=rejected,
    )


def verify_manifest(
    path: Path, *, expected_kind: str | None = None, allow_synthetic: bool = False
) -> AssetManifest:
    path = _checked(Path(path).absolute())
    manifest = AssetManifest.model_validate_json(path.read_bytes())
    if expected_kind is not None and manifest.kind != expected_kind:
        raise ValueError("manifest kind mismatch")
    if manifest.provenance == "synthetic" and not allow_synthetic:
        raise ValueError("synthetic data requires explicit opt-in")
    rows, seen, located = [], set(), []
    for item in manifest.files:
        relative = _relative(item.path)
        if relative.casefold() in seen:
            raise ValueError("duplicate manifest path")
        seen.add(relative.casefold())
        payload = _checked(path.parent / relative)
        if hashlib.sha256(payload.read_bytes()).hexdigest() != item.sha256:
            raise ValueError("payload SHA-256 mismatch")
        data = read_rows(payload)
        if len(data) != item.rows:
            raise ValueError("payload row count mismatch")
        rows.extend(data)
        located.extend((row, payload.parent) for row in data)
    if not rows:
        raise ValueError("empty asset")
    for name, count in _counts(manifest.kind, rows, manifest.split).items():
        if getattr(manifest, name) != count:
            raise ValueError("manifest count mismatch: " + name)
    if manifest.kind == "task":
        for row, base in located:
            if "task" in row:
                task_bytes = _checked(base / _relative(row["task"])).read_bytes()
                if hashlib.sha256(task_bytes).hexdigest() != row.get("task_sha256"):
                    raise ValueError("referenced task SHA-256 mismatch")
                task = TaskSpec.model_validate_json(task_bytes)
            else:
                task = TaskSpec.model_validate(row)
            if task.task_id != row["task_id"] or task.split != manifest.split:
                raise ValueError("task identity or split mismatch")
    else:
        reference = manifest.task_manifest
        if reference is None:
            raise ValueError("trajectory assets require a frozen task manifest")
        target = _checked(path.parent / _relative(reference.path))
        if target == path or hashlib.sha256(target.read_bytes()).hexdigest() != reference.sha256:
            raise ValueError("task manifest reference hash mismatch")
        task_manifest = verify_manifest(
            target, expected_kind="task", allow_synthetic=allow_synthetic
        )
        if task_manifest.split != manifest.split or task_manifest.provenance != manifest.provenance:
            raise ValueError("trajectory and task split/provenance differ")
        initial_states = {}
        for file in task_manifest.files:
            location = target.parent / file.path
            for task_row in read_rows(location):
                spec = (
                    TaskSpec.model_validate_json((location.parent / task_row["task"]).read_bytes())
                    if "task" in task_row
                    else TaskSpec.model_validate(task_row)
                )
                initial_states[spec.task_id] = task_row.get("snapshot_hash", spec.initial_snapshot)
        task_ids = set(initial_states)
        workspace_ids = {}
        for row, base in located:
            if manifest.kind == "sft":
                if row["task_id"] not in task_ids:
                    raise ValueError("unregistered SFT task")
                _verify_sft_event(row, base, manifest.provenance)
            else:
                trajectory = Trajectory.model_validate(row["trajectory"])
                if trajectory.episode.task_id not in task_ids:
                    raise ValueError("unregistered GRPO task")
                if trajectory.initial_snapshot != initial_states[trajectory.episode.task_id]:
                    raise ValueError("GRPO initial snapshot differs from frozen task manifest")
                workspace_ids[trajectory.episode.episode_id] = _verify_grpo_events(
                    row, base, manifest.provenance
                )
        if manifest.kind == "grpo":
            groups: dict[str, list[Trajectory]] = {}
            for row in rows:
                trajectory = Trajectory.model_validate(row["trajectory"])
                groups.setdefault(trajectory.episode.group_id, []).append(trajectory)
            for group in groups.values():
                if (
                    len(group) != 4
                    or len({t.episode.episode_id for t in group}) != 4
                    or len({workspace_ids[t.episode.episode_id] for t in group}) != 4
                    or len(
                        {
                            (t.episode.task_id, t.initial_snapshot, t.episode.policy_version)
                            for t in group
                        }
                    )
                    != 1
                    or len({t.env_seed for t in group}) != 1
                    or len(
                        {
                            json.dumps(
                                t.episode.model_dump(mode="json")["model_revisions"], sort_keys=True
                            )
                            for t in group
                        }
                    )
                    != 1
                ):
                    raise ValueError(
                        "GRPO group must contain four independent same-policy episodes"
                    )
    return manifest


def _verify_grpo_events(row: dict, base: Path, provenance: str) -> str:
    trajectory = Trajectory.model_validate(row["trajectory"])
    if row.get("provenance") != provenance:
        raise ValueError("GRPO provenance mismatch")
    event_path = _checked(base / _relative(row["event_file"]))
    if hashlib.sha256(event_path.read_bytes()).hexdigest() != row.get("event_sha256"):
        raise ValueError("GRPO event hash mismatch")
    events = read_rows(event_path)
    own_events = [
        event for event in events if event.get("episode_id") == trajectory.episode.episode_id
    ]
    starts = [
        event.get("payload", event) for event in own_events if event.get("kind") == "episode_start"
    ]
    ends = [
        event.get("payload", event) for event in own_events if event.get("kind") == "episode_end"
    ]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("GRPO needs exactly one recorded start and terminal event")
    start = starts[0]
    if (
        start.get("env_seed") != trajectory.env_seed
        or not _execution_matches_asset(start.get("synthetic"), provenance)
        or start.get("task_id") != trajectory.episode.task_id
        or start.get("policy_version") != trajectory.episode.policy_version
        or start.get("initial_hash") != trajectory.initial_snapshot
    ):
        raise ValueError("GRPO initial state differs from recorded episode start")
    terminal = EpisodeRecord.model_validate(ends[0]["record"])
    if terminal.model_dump(exclude={"grade", "reward"}) != trajectory.episode.model_dump(
        exclude={"grade", "reward"}
    ):
        raise ValueError("GRPO terminal record differs from original episode")
    host_path = _checked(base / _relative(row["host_record_file"]))
    if hashlib.sha256(host_path.read_bytes()).hexdigest() != row.get("host_record_sha256"):
        raise ValueError("GRPO host grading record hash mismatch")
    host = json.loads(host_path.read_bytes())
    if "attempts" in host:
        matches = [
            item["episode"]
            for item in host["attempts"]
            if item["episode"]["episode_id"] == trajectory.episode.episode_id
        ]
        if len(matches) != 1:
            raise ValueError("GRPO host group must identify one episode uniquely")
        host = matches[0]
    if EpisodeRecord.model_validate(host) != trajectory.episode:
        raise ValueError("GRPO grade/reward differ from host record")
    generated = []
    observations, actions, paired = [], set(), set()
    workspaces = set()
    for event in events:
        if event.get("episode_id") != trajectory.episode.episode_id:
            continue
        if event.get("kind") not in {"action", "observation"}:
            continue
        payload = event.get("payload", event)
        workspace = payload.get("workspace_id")
        if not isinstance(workspace, str) or not workspace:
            raise ValueError("GRPO event workspace identity required")
        workspaces.add(workspace)
        if (
            payload.get("task_id") != trajectory.episode.task_id
            or payload.get("policy_version") != trajectory.episode.policy_version
            or payload.get("synthetic") is not start.get("synthetic")
            or not _execution_matches_asset(payload.get("synthetic"), provenance)
            or payload.get("initial_hash") != trajectory.initial_snapshot
            or payload.get("group_id") != trajectory.episode.group_id
        ):
            raise ValueError("GRPO event identity/provenance mismatch")
        if event.get("kind") == "action" and payload.get("role") == "main":
            if not event.get("event_id") or event["event_id"] in actions:
                raise ValueError("duplicate/missing GRPO action event")
            actions.add(event["event_id"])
            generated.append(payload.get("main_generation"))
        elif event.get("kind") == "observation":
            if payload.get("action_id") not in actions or payload["action_id"] in paired:
                raise ValueError("unpaired GRPO observation")
            paired.add(payload["action_id"])
            observations.append(payload.get("observation"))
    if actions != paired:
        raise ValueError("incomplete GRPO action/observation sequence")
    if generated != [item.model_dump(mode="json") for item in trajectory.main_generations]:
        raise ValueError("GRPO generations differ from recorded policy output")
    if observations != [item.model_dump(mode="json") for item in trajectory.observations]:
        raise ValueError("GRPO observations differ from recorded tool output")
    if len(workspaces) != 1:
        raise ValueError("one distinct workspace required per episode")
    return workspaces.pop()


def _verify_sft_event(row: dict, base: Path, provenance: str) -> None:
    required = (
        "teacher_model_id",
        "teacher_revision",
        "tokenizer_revision",
        "policy_version",
        "event_file",
        "event_sha256",
        "event_id",
        "acceptance_reason",
    )
    if any(not isinstance(row.get(key), str) or not row[key] for key in required):
        raise ValueError("SFT teacher, event reference and acceptance reason required")
    if row.get("acceptance") not in {"accepted", "rejected"} or row.get("provenance") != provenance:
        raise ValueError("SFT acceptance/provenance mismatch")
    event_path = _checked(base / _relative(row["event_file"]))
    if hashlib.sha256(event_path.read_bytes()).hexdigest() != row["event_sha256"]:
        raise ValueError("SFT event hash mismatch")
    matches = [event for event in read_rows(event_path) if event.get("event_id") == row["event_id"]]
    if len(matches) != 1:
        raise ValueError("SFT event reference must resolve uniquely")
    event = matches[0]
    payload = event.get("payload", event)
    generation = payload.get("main_generation", payload)
    if event.get("kind") != "action" or payload.get("role") != "main":
        raise ValueError("SFT labels must reference a Main action")
    if (
        event.get("episode_id", payload.get("episode_id")) != row["episode_id"]
        or payload.get("task_id") != row["task_id"]
        or not _execution_matches_asset(payload.get("synthetic"), provenance)
        or payload.get("teacher_model_id") != row["teacher_model_id"]
        or payload.get("teacher_revision") != row["teacher_revision"]
        or payload.get("tokenizer_revision") != row.get("tokenizer_revision")
        or payload.get("policy_version") != row.get("policy_version")
    ):
        raise ValueError("SFT event identity/provenance mismatch")
    if any(
        generation.get(key) != row.get(key)
        for key in ("input_ids", "generated_ids", "loss_mask", "main_step")
    ):
        raise ValueError("SFT labels differ from the original Main generation")


def build_manifest(
    directory: Path,
    files: tuple[str, ...],
    *,
    kind: str,
    source: str,
    revision: str,
    license_id: str,
    provenance: str,
    split: str,
    task_manifest: FileReference | None = None,
) -> AssetManifest:
    """Compute counts and hashes; caller writes only the manifest, not private rows."""
    entries, rows = [], []
    for name in files:
        relative = _relative(name)
        path = _checked(Path(directory).absolute() / relative)
        data = read_rows(path)
        rows.extend(data)
        entries.append(
            ManifestFile(
                path=relative, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(data)
            )
        )
    return AssetManifest(
        kind=kind,
        source=source,
        revision=revision,
        license_id=license_id,
        provenance=provenance,
        split=split,
        files=tuple(entries),
        task_manifest=task_manifest,
        **_counts(kind, rows, split),
    )
