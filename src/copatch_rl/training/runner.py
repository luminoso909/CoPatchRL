"""Config-driven local training with verified inputs and update-boundary recovery.

The job consumes recorded Main token IDs for SFT and fresh Harness groups for
GRPO. Candidate execution remains in C's sandbox. Journal records are host-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any, Literal
from uuid import uuid4

import torch
from pydantic import Field, NonNegativeInt, PositiveInt

from copatch_rl.contracts import ContractModel, EpisodeRecord, NonEmpty
from copatch_rl.training.assets import asset_sha256, verify_assets
from copatch_rl.training.checkpoint import (
    CheckpointState,
    _read_checkpoint,
    load_checkpoint,
    load_main_adapter,
    save_checkpoint,
)
from copatch_rl.training.config import TrainingSettings
from copatch_rl.training.grpo_adapter import sample_and_update
from copatch_rl.training.lineage import AdapterLineage, BaseIdentity, load_lineage
from copatch_rl.training.model_setup import prepare_training
from copatch_rl.training.sft import SFTDecision, main_supervision, sft_step


class RunSettings(ContractModel):
    run_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")]
    assets_config: Path
    input_manifest: Path
    output_dir: Path
    assets_root: Path | None = None
    device: str = "cpu"
    seed: NonNegativeInt = 42
    max_steps: PositiveInt = 1
    batch_size: PositiveInt = 1
    shuffle: bool = True
    allow_synthetic: bool = False
    initial_checkpoint: Path | None = None


class DecisionRow(ContractModel):
    schema_version: Literal[1] = 1
    task_id: NonEmpty
    episode_id: NonEmpty
    main_step: NonNegativeInt
    split: Literal["train"]
    policy_version: NonEmpty
    tokenizer_revision: NonEmpty
    role: Literal["main"]
    teacher_model_id: NonEmpty
    teacher_revision: NonEmpty
    event_file: NonEmpty
    event_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    event_id: NonEmpty
    acceptance: Literal["accepted", "rejected"]
    acceptance_reason: NonEmpty
    provenance: Literal["synthetic", "real"]
    input_ids: tuple[Annotated[int, Field(strict=True, ge=0)], ...]
    generated_ids: tuple[Annotated[int, Field(strict=True, ge=0)], ...]
    loss_mask: tuple[Annotated[bool, Field(strict=True)], ...]


class TaskRow(ContractModel):
    task_id: NonEmpty
    task: Path
    task_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    runtime: Path
    grader: Path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _append(path: Path, value: object) -> None:
    with path.open("ab") as stream:
        stream.write(_json_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _path(value: Path, base: Path) -> Path:
    value = value.expanduser()
    return (value if value.is_absolute() else base / value).resolve()


@contextmanager
def _run_lock(path: Path) -> Iterator[None]:
    """A released OS lock permits recovery after a process exits or crashes."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            stream.write(b"\0")
            stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _load_rows(
    path: Path, stage: str, allow_synthetic: bool
) -> tuple[Any, list[tuple[Path, dict]]]:
    from copatch_rl.data.manifests import verify_manifest

    manifest = verify_manifest(
        path, expected_kind="sft" if stage == "sft" else "task", allow_synthetic=allow_synthetic
    )
    if manifest.split != "train":
        raise ValueError("training requires an explicitly Train manifest")
    rows = []
    for entry in manifest.files:
        source = path.parent / entry.path
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append((source.parent, json.loads(line)))
    if not rows:
        raise ValueError("training manifest contains no rows")
    return manifest, rows


def _sft_rows(rows: list[tuple[Path, dict]], revision: str) -> list[SFTDecision]:
    decisions = []
    seen = set()
    identities: dict[str, tuple[str, ...]] = {}
    for _, raw in rows:
        row = DecisionRow.model_validate(raw)
        if row.acceptance == "rejected":
            continue
        key = (row.task_id, row.episode_id, row.main_step)
        if key in seen:
            raise ValueError("duplicate SFT Main decision")
        seen.add(key)
        identity = (row.task_id, row.policy_version, row.teacher_model_id, row.teacher_revision)
        if identities.setdefault(row.episode_id, identity) != identity:
            raise ValueError("one SFT episode mixes Teacher policies or task identities")
        if row.tokenizer_revision != revision:
            raise ValueError("SFT token IDs belong to a different tokenizer revision")
        decision = SFTDecision(row.input_ids, row.generated_ids, row.loss_mask)
        main_supervision(decision)
        decisions.append(decision)
    if not decisions:
        raise ValueError("SFT manifest contains no accepted Main decisions")
    return decisions


def _task_rows(rows: list[tuple[Path, dict]], registry: Any) -> list[TaskRow]:
    main_asset = registry.assets["main_qwen"]
    tasks = []
    seen = set()
    for base, raw in rows:
        row = TaskRow.model_validate(raw)
        if row.task_id in seen:
            raise ValueError("duplicate GRPO task in the sampling schedule")
        seen.add(row.task_id)
        row = row.model_copy(
            update={name: _path(getattr(row, name), base) for name in ("task", "runtime", "grader")}
        )
        with row.runtime.open("rb") as stream:
            runtime = tomllib.load(stream)
        main = runtime["main"]
        if (
            main.get("model_id") != main_asset.model_id
            or main.get("revision") != main_asset.revision
            or _path(Path(main["model_path"]), row.runtime.parent) != main_asset.path.resolve()
            or main.get("adapter_path") is not None
        ):
            raise ValueError("GRPO runtime Main differs from the verified training asset")
        sub = runtime["sub"]
        for role in ("planner", "coder", "reviewer"):
            asset = registry.assets[registry.role_assets[role]]
            if (
                sub.get("model_id") != asset.model_id
                or sub.get("revision") != asset.revision
                or _path(Path(sub["model_path"]), row.runtime.parent) != asset.path.resolve()
                or sub.get("adapter_path") is not None
            ):
                raise ValueError("GRPO runtime Sub differs from the verified frozen asset")
        tasks.append(row)
    return tasks


def _task_fingerprints(tasks: list[TaskRow]) -> str:
    from copatch_rl.app.config import task_asset_path

    fingerprints = []
    for row in tasks:
        hashes = [_digest(getattr(row, field)) for field in ("task", "runtime", "grader")]
        with row.runtime.open("rb") as stream:
            execution = tomllib.load(stream)["execution"]
        # Pin the actual task state and public cases as well as their config paths.
        for name in ("initial_root", "public_suite", "repository_suite"):
            if name in execution:
                hashes.append(
                    asset_sha256(task_asset_path(execution[name], row.runtime.parent, row.task))
                )
        fingerprints.append(hashes)
    return hashlib.sha256(_json_bytes(fingerprints)).hexdigest()


def _batch_indices(size: int, count: int, cursor: int, seed: int, shuffle: bool) -> list[int]:
    indices = []
    for position in range(cursor, cursor + count):
        epoch, offset = divmod(position, size)
        order = list(range(size))
        if shuffle:
            random.Random(seed + epoch).shuffle(order)
        indices.append(order[offset])
    return indices


def _journal_recovery(path: Path) -> None:
    """Keep complete factual entries and retain an interrupted write separately."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        complete, _, partial = data.rpartition(b"\n")
        path.with_suffix(f".partial-{uuid4().hex}.bin").write_bytes(partial)
        with path.open("wb") as stream:
            stream.write(complete + b"\n" if complete else b"")
            stream.flush()
            os.fsync(stream.fileno())
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line)


def run_training(config_path: Path, *, stage: str, resume: bool = False) -> dict:
    """Run SFT batches or fresh G=4 groups, resuming only committed optimizer state.

    A restarted, unfinished GRPO group gets a fresh attempt ID; its old event and
    cost evidence remains in the journal and Harness artifacts. It is never reused
    as an off-policy training group.
    """
    if stage not in {"sft", "grpo"}:
        raise ValueError("stage must be sft or grpo")
    config_path = Path(config_path).resolve()
    with config_path.open("rb") as stream:
        raw = tomllib.load(stream)
    run = RunSettings.model_validate(raw.pop("run"))
    settings = TrainingSettings.model_validate(raw)
    if stage == "grpo" and (settings.grpo.group_size != 4 or run.batch_size != 1):
        raise ValueError("the configured GRPO job requires G=4 and one task per group")
    if (stage == "grpo") != (run.initial_checkpoint is not None):
        raise ValueError("only GRPO jobs require an initial SFT checkpoint")
    run = run.model_copy(
        update={
            field: _path(getattr(run, field), config_path.parent)
            for field in (
                "assets_config",
                "assets_root",
                "input_manifest",
                "output_dir",
                "initial_checkpoint",
            )
            if getattr(run, field) is not None
        }
    )
    registry = verify_assets(run.assets_config, root=run.assets_root, asset_ids=("main_qwen",))
    if stage == "grpo":
        registry = verify_assets(
            run.assets_config, root=run.assets_root, asset_ids=set(registry.role_assets.values())
        )
    main_asset = registry.assets["main_qwen"]
    manifest, raw_rows = _load_rows(run.input_manifest, stage, run.allow_synthetic)
    decisions = _sft_rows(raw_rows, main_asset.revision) if stage == "sft" else []
    tasks = _task_rows(raw_rows, registry) if stage == "grpo" else []
    identity = {
        "stage": stage,
        "config_sha256": _digest(config_path),
        "manifest_sha256": _digest(run.input_manifest),
        "base_model": main_asset.model_id,
        "base_revision": main_asset.revision,
        "base_sha256": main_asset.checksum,
        "lora_sha256": hashlib.sha256(_json_bytes(settings.model.model_dump())).hexdigest(),
    }
    if tasks:
        identity["task_inputs_sha256"] = _task_fingerprints(tasks)
        identity["frozen_sub_sha256"] = hashlib.sha256(
            _json_bytes({key: value.checksum for key, value in registry.assets.items()})
        ).hexdigest()
    if run.initial_checkpoint is not None:
        identity["initial_checkpoint_sha256"] = _digest(run.initial_checkpoint)
    run.output_dir.mkdir(parents=True, exist_ok=True)
    with _run_lock(run.output_dir / ".training.lock"):
        return _execute(
            run,
            settings,
            identity,
            manifest.provenance,
            decisions,
            tasks,
            resume,
            input_counts={
                name: getattr(manifest, name)
                for name in (
                    "task_count",
                    "decision_count",
                    "accepted_decisions",
                    "rejected_decisions",
                    "valid_main_tokens",
                )
            },
        )


def _persist_group(path: Path, group, provenance: str) -> None:
    _write_json(
        path,
        {
            "group_id": group.group_id,
            "provenance": provenance,
            "attempts": [
                {"episode": a.episode.model_dump(mode="json"), "trace_error": a.trace_error}
                for a in group.attempts
            ],
            "trajectories": [t.model_dump(mode="json") for t in group.trajectories],
        },
    )


def _sampled_costs(directory: Path, journal: Path) -> dict:
    """Count every persisted sampling attempt, including uncommitted/retried groups."""
    episodes = {}
    persisted_groups = set()
    for path in sorted((directory / "groups").glob("*.json")):
        group = json.loads(path.read_text(encoding="utf-8"))
        persisted_groups.add(group["group_id"])
        for attempt in group["attempts"]:
            record = EpisodeRecord.model_validate(attempt["episode"])
            if record.episode_id in episodes:
                raise ValueError("duplicate persisted rollout episode")
            episodes[record.episode_id] = record
    started = set()
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "attempt_started":
                started.add(event["attempt_id"])
    unknown = sum(record.cost_usd is None for record in episodes.values())
    known = sum(record.cost_usd or 0.0 for record in episodes.values())
    unresolved = len(started - persisted_groups)
    return {
        "known_cost_usd": known,
        "unknown_cost_episodes": unknown,
        "observed_episodes": len(episodes),
        "unresolved_sampling_attempts": unresolved,
        "cost_usd": None if unknown or unresolved else known,
    }


def _base_identity(identity: dict) -> BaseIdentity:
    return BaseIdentity(
        model_id=identity["base_model"],
        revision=identity["base_revision"],
        sha256=identity["base_sha256"],
        lora=identity["lora_sha256"],
    )


def _verified_sft_export(checkpoint: Path, identity: dict) -> tuple[dict, Path, AdapterLineage]:
    """Bind the exact starting checkpoint to its completed, exported SFT adapter."""
    source_identity = json.loads(checkpoint.with_name("identity.json").read_text())
    summary = json.loads(checkpoint.with_name("summary.json").read_text())
    if source_identity.get("stage") != "sft" or _base_identity(source_identity) != _base_identity(
        identity
    ):
        raise ValueError("GRPO must start from SFT with the same base and LoRA")
    # Only a sibling export of this checkpoint is eligible, even after relocating a run.
    adapter = checkpoint.parent / f"adapter-step-{summary['completed_steps']}"
    lineage = load_lineage(adapter)
    payload = _read_checkpoint(checkpoint)
    if (
        summary.get("stage") != "sft"
        or lineage.stage != "sft"
        or lineage.base_identity != _base_identity(identity)
        or lineage.checkpoint_sha256 != _digest(checkpoint)
        or summary.get("checkpoint_sha256") != lineage.checkpoint_sha256
        or summary.get("adapter_sha256") != asset_sha256(adapter)
        or payload.get("identity") != source_identity
        or payload.get("progress", {}).get("global_step") != lineage.completed_steps
        or summary["completed_steps"] != lineage.completed_steps
    ):
        raise ValueError("SFT checkpoint, export and lineage do not describe the same update")
    return source_identity, adapter, lineage


def _check_export_matches_model(adapter: Path, model: Any) -> None:
    from peft import LoraConfig, get_peft_model_state_dict
    from safetensors.torch import load_file

    recorded = load_file(str(adapter / "adapter_model.safetensors"))
    current = get_peft_model_state_dict(model)
    if recorded.keys() != current.keys() or any(
        recorded[key].dtype != value.dtype
        or recorded[key].shape != value.shape
        or not torch.equal(recorded[key], value.detach().cpu())
        for key, value in current.items()
    ):
        raise ValueError("SFT exported adapter tensors differ from the source checkpoint")
    exported = LoraConfig(**json.loads((adapter / "adapter_config.json").read_text())).to_dict()
    configured = next(iter(model.peft_config.values())).to_dict()
    for values in (exported, configured):
        values.pop("inference_mode", None)
    if exported != configured:
        raise ValueError("SFT exported LoRA configuration differs from the source checkpoint")


def _execute(
    run,
    settings,
    identity,
    provenance,
    decisions,
    tasks,
    resume,
    *,
    build_task=None,
    input_counts=None,
):
    checkpoint = run.output_dir / "checkpoint.pt"
    identity_path = run.output_dir / "identity.json"
    journal = run.output_dir / "training.jsonl"
    source = None
    if identity["stage"] == "grpo":
        source = _verified_sft_export(run.initial_checkpoint, identity)
        identity = {
            **identity,
            "initial_checkpoint_sha256": source[2].checkpoint_sha256,
            "source_sft_adapter_sha256": asset_sha256(source[1]),
        }
    if not resume and (checkpoint.exists() or identity_path.exists()):
        raise FileExistsError("training output exists; use --resume with the same configuration")
    if resume and (not identity_path.exists() or json.loads(identity_path.read_text()) != identity):
        raise ValueError("training resume identity changed")
    if resume:
        _journal_recovery(journal)
    random.seed(run.seed)
    torch.manual_seed(run.seed)
    model, tokenizer, optimizer = prepare_training(
        settings,
        identity["stage"],
        run.assets_config,
        assets_root=run.assets_root,
        device=run.device,
    )
    stage = identity["stage"]
    if source is not None:
        load_main_adapter(run.initial_checkpoint, model, identity=source[0])
        _check_export_matches_model(source[1], model)
    state = CheckpointState(
        global_step=0,
        sampler_state={
            "cursor": 0,
            "optimizer_updates": 0,
            "known_cost_usd": 0.0,
            "unknown_cost_episodes": 0,
        },
    )
    if resume:
        state = load_checkpoint(checkpoint, model, optimizer, identity=identity)
    else:
        _write_json(identity_path, identity)
        save_checkpoint(checkpoint, model, optimizer, identity=identity, state=state)
    required = {"cursor", "optimizer_updates", "known_cost_usd", "unknown_cost_episodes"}
    if state.sampler_state.keys() != required:
        raise ValueError("invalid training sampler checkpoint")
    for field in ("cursor", "optimizer_updates", "unknown_cost_episodes"):
        if type(state.sampler_state[field]) is not int or state.sampler_state[field] < 0:
            raise ValueError("invalid training sampler counter")
    if state.sampler_state["cursor"] != state.global_step * run.batch_size:
        raise ValueError("training cursor differs from the checkpoint update boundary")
    prepared_tasks = {}
    # Share frozen weights across task factories; sessions and workspaces stay independent.
    client_cache = {}
    started = time.monotonic()
    for step in range(state.global_step, run.max_steps):
        attempt_id = f"{run.run_id}-{step}-{uuid4().hex[:8]}"
        cursor = state.sampler_state["cursor"]
        size = len(decisions) if stage == "sft" else len(tasks)
        indices = _batch_indices(size, run.batch_size, cursor, run.seed, run.shuffle)
        _append(
            journal,
            {
                "event": "attempt_started",
                "step": step,
                "attempt_id": attempt_id,
                "indices": indices,
                "provenance": provenance,
            },
        )
        known_cost = 0.0
        unknown_cost = 0
        try:
            if stage == "sft":
                loss = sft_step(model, optimizer, [decisions[i] for i in indices])
                result = {
                    "loss": loss,
                    "updated": True,
                    "active_tokens": sum(sum(decisions[i].loss_mask) for i in indices),
                }
            else:
                row = tasks[indices[0]]
                if build_task is None:
                    from copatch_rl.app.training import build_training_task

                    build_task = build_training_task
                if row.task_id not in prepared_tasks:
                    prepared_tasks[row.task_id] = build_task(
                        row.task,
                        row.runtime,
                        row.grader,
                        model=model,
                        tokenizer=tokenizer,
                        artifacts=run.output_dir / "episodes",
                        temperature=settings.grpo.temperature,
                        top_p=settings.grpo.top_p,
                        client_cache=client_cache,
                    )
                adapter, task, config = prepared_tasks[row.task_id]
                if task.task_id != row.task_id or task.split != "train" or config.mode != "local":
                    raise ValueError("GRPO task identity/split/mode does not match its schedule")
                config = config.model_copy(update={"policy_version": f"{run.run_id}-{step}"})
                outcome = sample_and_update(
                    model,
                    optimizer,
                    adapter,
                    task,
                    config,
                    settings=settings.grpo,
                    group_id=attempt_id,
                    before_update=lambda group: _persist_group(
                        run.output_dir / "groups" / f"{attempt_id}.json", group, provenance
                    ),
                )
                attempts = [
                    {"episode": a.episode.model_dump(mode="json"), "trace_error": a.trace_error}
                    for a in outcome.group.attempts
                ]
                known_cost = sum(a.episode.cost_usd or 0.0 for a in outcome.group.attempts)
                unknown_cost = sum(a.episode.cost_usd is None for a in outcome.group.attempts)
                result = {
                    "loss": outcome.loss,
                    "updated": outcome.loss is not None,
                    "complete_group": outcome.group.complete,
                    "active_tokens": outcome.active_tokens,
                    "advantages": outcome.advantages,
                    "attempts": attempts,
                    "known_cost_usd": known_cost,
                    "unknown_cost_episodes": unknown_cost,
                }
            _append(
                journal,
                {"event": "attempt_result", "step": step, "attempt_id": attempt_id, **result},
            )
            state = CheckpointState(
                global_step=step + 1,
                sampler_state={
                    "cursor": cursor + run.batch_size,
                    "optimizer_updates": state.sampler_state["optimizer_updates"]
                    + int(result["updated"]),
                    "known_cost_usd": state.sampler_state["known_cost_usd"] + known_cost,
                    "unknown_cost_episodes": state.sampler_state["unknown_cost_episodes"]
                    + unknown_cost,
                },
            )
            save_checkpoint(checkpoint, model, optimizer, identity=identity, state=state)
            _append(
                journal, {"event": "checkpoint_committed", "step": step, "attempt_id": attempt_id}
            )
        except (Exception, KeyboardInterrupt) as error:
            _append(
                journal,
                {
                    "event": "attempt_interrupted",
                    "step": step,
                    "attempt_id": attempt_id,
                    "error_type": type(error).__name__,
                    "cost_usd": None,
                },
            )
            raise
    adapter_path = run.output_dir / f"adapter-step-{state.global_step}"
    # The resumable checkpoint is authoritative; export is regenerated on recovery.
    model.save_pretrained(adapter_path, safe_serialization=True)
    lineage = AdapterLineage(
        stage=stage,
        base_identity=_base_identity(identity),
        checkpoint_sha256=_digest(checkpoint),
        completed_steps=state.global_step,
        adapter_weights_sha256=_digest(adapter_path / "adapter_model.safetensors"),
        adapter_config_sha256=_digest(adapter_path / "adapter_config.json"),
        source_sft_adapter_sha256=identity.get("source_sft_adapter_sha256"),
        source_sft_checkpoint_sha256=identity.get("initial_checkpoint_sha256"),
    )
    _write_json(adapter_path / "copatch_lineage.json", lineage.model_dump(mode="json"))
    summary = {
        "stage": stage,
        "run_id": run.run_id,
        "provenance": provenance,
        "input_counts": input_counts,
        "completed_steps": state.global_step,
        **state.sampler_state,
        "checkpoint": str(checkpoint),
        "adapter": str(adapter_path),
        "checkpoint_sha256": lineage.checkpoint_sha256,
        "adapter_sha256": asset_sha256(adapter_path),
        "elapsed_seconds": time.monotonic() - started,
    }
    if stage == "grpo":
        summary["committed_known_cost_usd"] = summary["known_cost_usd"]
        summary["committed_unknown_cost_episodes"] = summary["unknown_cost_episodes"]
        summary.update(_sampled_costs(run.output_dir, journal))
    _write_json(run.output_dir / "summary.json", summary)
    return summary
