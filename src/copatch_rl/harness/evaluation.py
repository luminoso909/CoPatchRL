"""Host-only bridges to C evaluation and trajectory validation.

The public workflow still returns EpisodeRecord. C's current Outcome cannot express
missing submissions or unknown costs; those attempts are retained as host failures,
then rejected explicitly rather than inventing snapshot IDs or zero-cost outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from copatch_rl.contracts import (
    EpisodeRecord,
    ErrorCode,
    GraderResult,
    MainGeneration,
    RunConfig,
    TaskSpec,
)


@dataclass(frozen=True)
class HostFailure:
    task_id: str
    condition: str
    seed: int
    reason: str
    episode_id: str | None = None
    terminated_by: str | None = None
    submitted_snapshot_id: str | None = None
    cost_usd: float | None = None


class EvaluationBoundaryError(RuntimeError):
    def __init__(self, failure: HostFailure) -> None:
        super().__init__(failure.reason)
        self.failure = failure


class EpisodeNotSubmitted(EvaluationBoundaryError):
    pass


class EvaluationAdapter:
    """C Runner callable enforcing frozen mode, budget, allowlist and initial source.

    The host factory must additionally bind the condition's workflow, model/prompt
    revisions and implementation hashes to its Runtime; those assets are not exposed
    by the unchanged public RunConfig contract and cannot be inferred here.
    """

    def __init__(
        self,
        run_episode: Callable[[TaskSpec, RunConfig], EpisodeRecord],
        *,
        task_resolver: Callable[[Any], TaskSpec],
        config_resolver: Callable[[Any, int], RunConfig],
        initial_hash: Callable[[EpisodeRecord], str],
        real: Callable[[EpisodeRecord], bool],
        failure_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.run_episode = run_episode
        self._task = task_resolver
        self._config = config_resolver
        self._initial_hash = initial_hash
        self._real = real
        self._failure_sink = failure_sink
        self.failures: list[HostFailure] = []

    def _fail(self, failure: HostFailure, *, not_submitted: bool = False) -> None:
        self.failures.append(failure)
        if self._failure_sink is not None:
            self._failure_sink(asdict(failure))
        error = EpisodeNotSubmitted if not_submitted else EvaluationBoundaryError
        raise error(failure)

    def __call__(self, condition: Any, entry: Any, seed: int) -> Any:
        from copatch_rl.evaluation.runner import Outcome

        group = str(condition.group)
        try:
            task = self._task(entry)
            config = self._config(condition, seed)
        except Exception as exc:
            # No raw exception text, private task fields, or candidate output in failure logs.
            failure = HostFailure(entry.task_id, group, seed, "HARNESS_OR_RESOLVER_ERROR")
            try:
                self._fail(failure)
            except EvaluationBoundaryError as boundary:
                raise boundary from exc
        if not isinstance(task, TaskSpec) or not isinstance(config, RunConfig):
            self._fail(HostFailure(entry.task_id, group, seed, "RESOLVER_CONTRACT_MISMATCH"))
        if task.task_id != entry.task_id or config.seed != seed:
            self._fail(HostFailure(entry.task_id, group, seed, "RESOLVER_IDENTITY_MISMATCH"))
        try:
            mode, budget, allowed = condition.mode, condition.budget, tuple(entry.allowed_files)
        except (AttributeError, TypeError) as exc:
            failure = HostFailure(entry.task_id, group, seed, "FROZEN_CONDITION_FIELDS_MISSING")
            try:
                self._fail(failure)
            except EvaluationBoundaryError as boundary:
                raise boundary from exc
        if mode not in {"Local", "Hybrid"} or config.mode != mode.lower():
            self._fail(HostFailure(entry.task_id, group, seed, "FROZEN_MODE_MISMATCH"))
        if task.budget != budget:
            self._fail(HostFailure(entry.task_id, group, seed, "FROZEN_BUDGET_MISMATCH"))
        if task.allowed_files != allowed:
            self._fail(HostFailure(entry.task_id, group, seed, "FROZEN_ALLOWED_FILES_MISMATCH"))
        try:
            episode = self.run_episode(task, config)
            if not isinstance(episode, EpisodeRecord):
                raise TypeError("Harness must return EpisodeRecord")
        except Exception as exc:
            failure = HostFailure(entry.task_id, group, seed, "HARNESS_OR_RESOLVER_ERROR")
            try:
                self._fail(failure)
            except EvaluationBoundaryError as boundary:
                raise boundary from exc
        common = {
            "task_id": entry.task_id,
            "condition": group,
            "seed": seed,
            "episode_id": episode.episode_id,
            "terminated_by": str(episode.ended_by),
            "submitted_snapshot_id": episode.final_snapshot_id,
            "cost_usd": episode.cost_usd,
        }
        if episode.task_id != task.task_id or episode.policy_version != config.policy_version:
            self._fail(HostFailure(**common, reason="EPISODE_IDENTITY_MISMATCH"))
        if episode.ended_by != ErrorCode.SUBMITTED or episode.final_snapshot_id is None:
            self._fail(HostFailure(**common, reason="EPISODE_NOT_SUBMITTED"), not_submitted=True)
        if episode.cost_usd is None:
            self._fail(HostFailure(**common, reason="C_OUTCOME_REQUIRES_KNOWN_COST"))
        try:
            initial = self._initial_hash(episode)
            real = self._real(episode)
        except Exception as exc:
            failure = HostFailure(**common, reason="PROVENANCE_RESOLUTION_ERROR")
            try:
                self._fail(failure)
            except EvaluationBoundaryError as boundary:
                raise boundary from exc
        if initial != entry.snapshot_hash or type(real) is not bool:
            self._fail(HostFailure(**common, reason="INITIAL_STATE_OR_PROVENANCE_MISMATCH"))
        return Outcome(
            submitted_snapshot_id=episode.final_snapshot_id,
            initial_hash=initial,
            terminated_by=str(episode.ended_by),
            cost=episode.cost_usd,
            real=real,
        )


def grader_status(grader: Any) -> Callable[[str, str], str]:
    """Adapt Grader.score's typed result to C Runner's status callable; no model tool."""

    def score(snapshot_id: str, task_id: str) -> str:
        result = grader.score(snapshot_id, task_id)
        if not isinstance(result, GraderResult):
            raise TypeError("Grader must return GraderResult")
        if (result.task_id, result.submitted_snapshot_id) != (task_id, snapshot_id):
            raise ValueError("Grader returned a different task or snapshot")
        return str(result.status)

    return score


def convert_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Make C's action/observation view without altering the complete B event log.

    Missing sampling arrays stay missing. Exact MainGeneration arrays are copied,
    never retokenized or reconstructed. Lifecycle events remain in the source log.
    """
    result = []
    text_keys = (
        "event_id",
        "episode_id",
        "task_id",
        "workspace_id",
        "policy_version",
        "initial_hash",
        "role",
        "code_hash",
    )
    for event in events:
        kind = event.get("kind")
        if kind not in {"action", "observation"}:
            continue
        raw = dict(event)
        payload = raw.pop("payload", None)
        if payload is not None:
            if not isinstance(payload, Mapping) or any(
                key in payload
                for key in ("event_id", "episode_id", "kind", "sequence", "timestamp")
            ):
                raise ValueError("Invalid event payload envelope")
            raw.update(payload)
        if any(not isinstance(raw.get(key), str) or not raw[key] for key in text_keys):
            raise ValueError("Action/observation requires complete identity and known code hash")
        if type(raw.get("sequence")) is not int or raw["sequence"] < 0:
            raise ValueError("Invalid event sequence")
        timestamp = raw.get("timestamp")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
            raise ValueError("Invalid event timestamp")
        if type(raw.get("synthetic")) is not bool:
            raise ValueError("Explicit event provenance required")
        row = {key: raw[key] for key in text_keys}
        row.update(
            kind=kind,
            sequence=raw["sequence"],
            timestamp=timestamp,
            synthetic=raw["synthetic"],
            group_id="" if raw.get("group_id") is None else raw["group_id"],
        )
        if not isinstance(row["group_id"], str):
            raise ValueError("Invalid rollout group")
        if kind == "observation":
            action_id = raw.get("action_id")
            if not isinstance(action_id, str) or not action_id:
                raise ValueError("Observation requires its action event ID")
            row["action_id"] = action_id
        else:
            visible = raw.get("visible_observation_ids", ())
            if not isinstance(visible, (list, tuple)) or any(
                not isinstance(x, str) for x in visible
            ):
                raise ValueError("Invalid visible observation references")
            row["visible_observation_ids"] = list(visible)
            generation = raw.get("main_generation")
            if generation is not None:
                if raw["role"] != "main":
                    raise ValueError("Only Main actions may carry trainable generation data")
                parsed = MainGeneration.model_validate(generation)
                for key in ("input_ids", "generated_ids", "old_logprobs", "loss_mask"):
                    row[key] = list(getattr(parsed, key))
                row["generation_params"] = dict(parsed.generation_params)
                row["main_step"] = parsed.main_step
        result.append(row)
    return result
