"""Episode orchestration. Grading and training stay outside the model loop."""

import hashlib
import json
import math
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from time import monotonic, time
from typing import Any, Iterator, Literal

from pydantic import ValidationError

from copatch_rl.agents.prompts import PROMPT_VERSION
from copatch_rl.contracts import (
    Action,
    EpisodeRecord,
    ErrorCode,
    MainGeneration,
    ModelClient,
    ModelResponse,
    Observation,
    Role,
    RunConfig,
    TaskSpec,
    ToolName,
    TraceContext,
    Trajectory,
)
from copatch_rl.core.budget import BudgetExceeded, BudgetState
from copatch_rl.core.registry import MAIN_TOOLS, SINGLE_TOOLS, SUB_TOOLS, validate_scope
from copatch_rl.harness.checkpoints import CheckpointStore
from copatch_rl.harness.context import Context
from copatch_rl.harness.events import EventStore
from copatch_rl.harness.execution import BackendError, ExecutionBackend

Workflow = Literal["dynamic", "fixed", "single"]


class EpisodePaused(RuntimeError):
    """An explicit, committed action boundary is ready for later resume."""


@dataclass
class Runtime:
    main_client: ModelClient
    sub_clients: dict[Role, ModelClient]
    backend: ExecutionBackend
    artifacts: Path
    workflow: Workflow = "dynamic"
    context_chars: int = 24000
    file_bytes: int = 128000
    readable_files: tuple[str, ...] = ()
    # Prices are explicitly supplied USD per million tokens; absent means unknown cost.
    prices: dict[Role, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.artifacts = Path(self.artifacts)
        if self.workflow not in ("dynamic", "fixed", "single"):
            raise ValueError("unknown workflow")
        if self.context_chars < 1000 or self.file_bytes < 1:
            raise ValueError("invalid context or file limit")
        if any(
            len(pair) != 2 or any(not math.isfinite(p) or p < 0 for p in pair)
            for pair in self.prices.values()
        ):
            raise ValueError("pricing must contain two finite nonnegative rates per role")
        if self.workflow == "dynamic":
            main_model = getattr(self.main_client, "model", None)
            for client in self.sub_clients.values():
                if not getattr(client, "synthetic", False) and (
                    client is self.main_client
                    or (main_model is not None and getattr(client, "model", None) is main_model)
                ):
                    raise ValueError("Main and frozen Sub must use independent model instances")


_runtime: ContextVar[Runtime | None] = ContextVar("copatch_runtime", default=None)


@contextmanager
def bind_runtime(runtime: Runtime) -> Iterator[None]:
    """Bind host dependencies without adding private fields to RunConfig."""
    token = _runtime.set(runtime)
    try:
        yield
    finally:
        _runtime.reset(token)


def run_episode(task: TaskSpec, config: RunConfig) -> EpisodeRecord:
    runtime = _runtime.get()
    if runtime is None:
        raise RuntimeError("bind a host Runtime before calling run_episode")
    return EpisodeRunner(runtime).run_episode(task, config)


class EpisodeRunner:
    """One active workspace per runner; independent rollouts use independent runtimes."""

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.events = EventStore(runtime.artifacts)
        self.checkpoints = CheckpointStore(runtime.artifacts / "checkpoints")

    def run_episode(
        self,
        task: TaskSpec,
        config: RunConfig,
        *,
        episode_id: str | None = None,
        group_id: str | None = None,
        pause_after_steps: int | None = None,
    ) -> EpisodeRecord:
        episode_id = episode_id or uuid.uuid4().hex
        if episode_id in self.events.list_episode_ids():
            raise ValueError("episode already exists; use resume_episode")
        if self.runtime.backend.code_hash() != self.runtime.backend.initial_hash:
            raise ValueError("new episodes require a fresh initial workspace")
        self.task, self.config = task, config
        self.episode_id, self.group_id = episode_id, group_id
        self.root_session_id = f"{episode_id}-main"
        self.budget = BudgetState(task.budget, time())
        self.context = Context(task.public_view(), self.runtime.context_chars)
        self.generations: list[MainGeneration] = []
        self.observations: list[Observation] = []
        self.model_revisions: dict[Role, str] = {}
        self.final_snapshot_id: str | None = None
        self.fixed_position = 0
        self.fixed_patch: dict | None = None
        self.known_cost = 0.0
        self.cost_complete = True
        self.synthetic = self._is_synthetic()
        self._emit(
            "episode_start",
            task_id=task.task_id,
            run_id=episode_id,
            policy_version=config.policy_version,
            env_seed=config.seed,
            workflow=self.runtime.workflow,
            initial_hash=self.runtime.backend.initial_hash,
            synthetic=self.synthetic,
        )
        self._emit(
            "session_start",
            session_id=self.root_session_id,
            parent_id=None,
            role="coder" if self.runtime.workflow == "single" else "main",
        )
        self._save()
        return self._loop(pause_after_steps)

    def _is_synthetic(self) -> bool:
        clients = list(self.runtime.sub_clients.values())
        if self.runtime.workflow == "single":
            clients = [self.runtime.sub_clients[Role.CODER]]
        elif self.runtime.workflow == "dynamic":
            clients.append(self.runtime.main_client)
        return bool(
            self.runtime.backend.synthetic or any(getattr(c, "synthetic", False) for c in clients)
        )

    def _runtime_fingerprint(self) -> str:
        def identity(client: ModelClient) -> dict:
            config = getattr(client, "settings", getattr(client, "config", None))
            return {
                "type": f"{type(client).__module__}.{type(client).__qualname__}",
                "config": asdict(config) if is_dataclass(config) else None,
                "identity": getattr(client, "identity", None),
            }

        payload = {
            "main": identity(self.runtime.main_client),
            "subs": {r.value: identity(c) for r, c in self.runtime.sub_clients.items()},
            "prompt": PROMPT_VERSION,
            "context_chars": self.runtime.context_chars,
            "file_bytes": self.runtime.file_bytes,
            "workflow": self.runtime.workflow,
            "readable_files": self.runtime.readable_files,
            "prices": {r.value: p for r, p in self.runtime.prices.items()},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _emit(self, kind: str, **payload: Any) -> dict:
        return self.events.append(self.episode_id, kind, **payload)

    def _identity(self, role: Role, code_hash: str) -> dict:
        return {
            "task_id": self.task.task_id,
            "workspace_id": self.runtime.backend.workspace_id,
            "policy_version": self.config.policy_version,
            "initial_hash": self.runtime.backend.initial_hash,
            "group_id": self.group_id,
            "role": role.value,
            "code_hash": code_hash,
            "synthetic": self.synthetic,
            "session_id": self.root_session_id,
            "main_step": max(0, self.budget.main_steps - 1),
        }

    def _budget_view(self) -> dict:
        return {
            "remaining_steps": self.budget.remaining_steps,
            "remaining_tokens": self.budget.remaining_tokens,
            "remaining_seconds": self.budget.remaining_seconds(),
            "sub_calls_used": self.budget.sub_calls,
            "tests_used": self.budget.public_tests,
            "revisions_used": self.budget.revisions,
            "readable_files": list(self.runtime.readable_files or self.task.allowed_files),
        }

    def _generate(
        self, client: ModelClient, role: Role, messages: list, tools: tuple, session_id: str
    ) -> ModelResponse:
        self.budget.check_time()
        if self.budget.remaining_tokens <= 0:
            raise BudgetExceeded("generated-token budget exhausted")
        trace = TraceContext(
            episode_id=self.episode_id,
            session_id=session_id,
            main_step=self.budget.main_steps - 1,
            policy_version=self.config.policy_version,
        )
        generate = getattr(client, "generate_limited", None)
        if generate is None:
            raise ValueError("runtime clients must implement B's bounded generate_limited adapter")
        # Store the exact input before the call; never reconstruct old prefixes from a summary.
        self._emit(
            "model_request",
            session_id=session_id,
            role=role.value,
            messages=[m.model_dump(mode="json") for m in messages],
            tools=[t.value for t in tools],
            trace=trace.model_dump(mode="json"),
        )
        try:
            response = generate(
                role,
                messages,
                tools,
                self.config,
                trace,
                max_output_tokens=self.budget.remaining_tokens,
                timeout=self.budget.remaining_seconds(),
            )
        except Exception as exc:
            if not getattr(client, "synthetic", False):
                self.cost_complete = False
            self._emit(
                "model_error",
                session_id=session_id,
                role=role.value,
                error_type=type(exc).__name__,
                provider=getattr(client, "metadata_for", lambda _: {})(trace),
            )
            raise
        if not isinstance(response, ModelResponse):
            self.cost_complete = False
            raise ValueError("model adapter did not return ModelResponse")
        metadata = getattr(client, "metadata_for", lambda _: {})(trace)
        self._emit(
            "model_response",
            session_id=session_id,
            role=role.value,
            response=response.model_dump(mode="json"),
            provider=metadata,
        )
        self.model_revisions[role] = (
            response.model_revision or f"unversioned:{response.returned_model}"
        )
        if response.usage is None:
            self.cost_complete = False
            raise ValueError("model usage unavailable; cannot enforce token budget")
        if role in self.runtime.prices:
            inp, out = self.runtime.prices[role]
            self.known_cost += (
                inp * response.usage.input_tokens + out * response.usage.output_tokens
            ) / 1e6
        elif not getattr(client, "synthetic", False):
            self.cost_complete = False
        if metadata.get("usage_unknown"):
            self.cost_complete = False
        self.budget.charge_tokens(response.usage.output_tokens)
        if metadata.get("usage_unknown"):
            raise ValueError("prior attempt usage unavailable; episode token budget is uncertain")
        if response.main_generation is not None:
            if role != Role.MAIN or response.main_generation.main_step != trace.main_step:
                raise ValueError("sampling segment has wrong role or step")
            self.generations.append(response.main_generation)
        self.budget.check_time()
        return response

    def _next_action(self, code_hash: str) -> tuple[Action, ModelResponse | None, list[str], Role]:
        if self.runtime.workflow == "fixed":
            return self._fixed_action(code_hash), None, [], Role.MAIN
        single = self.runtime.workflow == "single"
        role = Role.CODER if single else Role.MAIN
        messages, visible = self.context.main_view(code_hash, self._budget_view(), single=single)
        client = self.runtime.sub_clients[Role.CODER] if single else self.runtime.main_client
        offered = SINGLE_TOOLS if single else MAIN_TOOLS
        response = self._generate(client, role, messages, offered, self.root_session_id)
        if response.action is None:
            raise InvalidAction("model returned no valid action")
        action = response.action
        if action.main_step != self.budget.main_steps - 1 or action.tool_name not in offered:
            raise InvalidAction("model action has invalid host step or permissions")
        return action, response, visible, role

    def _fixed_action(self, code_hash: str) -> Action:
        sequence = ["plan", "code", "patch", "test", "review", "code", "patch", "test", "submit"]
        phase = sequence[min(self.fixed_position, len(sequence) - 1)]
        if phase == "plan":
            tool, args = ToolName.CALL_PLANNER, {"goal": self.task.description}
        elif phase == "code":
            tool, args = (
                ToolName.CALL_CODER,
                {
                    "instruction": "Implement or repair the public task using current feedback.",
                    "files": list(self.task.allowed_files),
                    "feedback": json.dumps(
                        [
                            o.model_dump(mode="json")
                            for o in self.observations
                            if o.code_hash == code_hash
                        ]
                    ),
                },
            )
        elif phase == "patch":
            if self.fixed_patch is None:
                raise InvalidAction("fixed Coder did not return a valid candidate patch")
            tool, args = ToolName.APPLY_PATCH, self.fixed_patch
        elif phase == "test":
            tool, args = ToolName.RUN_PUBLIC_TESTS, {"test_suite_id": self.task.public_suite_id}
        elif phase == "review":
            tool, args = (
                ToolName.CALL_REVIEWER,
                {"code_hash": code_hash, "focus": "Review public evidence and current code."},
            )
        else:
            tool, args = ToolName.SUBMIT, {"reason": "Fixed workflow completed."}
        return Action(tool_name=tool, arguments=args, main_step=self.budget.main_steps - 1)

    def _sub(self, action: Action, code_hash: str) -> dict:
        role = SUB_TOOLS[action.tool_name]
        if role == Role.REVIEWER and action.arguments["code_hash"] != code_hash:
            raise PermissionError("review request refers to stale code")
        session_id = f"{self.episode_id}-{role.value}-{self.budget.sub_calls}"
        self._emit(
            "session_start", session_id=session_id, parent_id=self.root_session_id, role=role.value
        )
        try:
            paths = action.arguments.get(
                "files", list(self.runtime.readable_files or self.task.allowed_files)
            )
            files = {path: self._read(path) for path in paths}
            messages = self.context.sub_view(role, action.arguments, files, code_hash)
            response = self._generate(
                self.runtime.sub_clients[role], role, messages, (), session_id
            )
            if response.action is not None:
                raise InvalidAction("delegated Sub attempted a tool call")
        except Exception:
            self._emit("session_end", session_id=session_id, role=role.value, status="error")
            raise
        self._emit("session_end", session_id=session_id, role=role.value, status="completed")
        candidate = None
        if role == Role.CODER:
            try:
                value = json.loads(response.text)
                if (
                    isinstance(value, dict)
                    and isinstance(value.get("path"), str)
                    and isinstance(value.get("patch"), str)
                ):
                    candidate = {"path": value["path"], "patch": value["patch"]}
            except json.JSONDecodeError:
                pass  # Free text remains visible; fixed workflow explicitly rejects absent patches.
            self.fixed_patch = candidate
        return {
            "role": role.value,
            "text": response.text,
            "candidate": candidate,
            "model": response.returned_model,
            "session_id": session_id,
        }

    def _read(self, path: str) -> str:
        text = self.runtime.backend.read_file(path)
        if len(text.encode("utf-8")) > self.runtime.file_bytes:
            raise PermissionError("file exceeds configured read limit")
        return text

    def _execute(self, action: Action, code_hash: str) -> tuple[str, dict, ErrorCode | None]:
        validate_scope(
            action,
            self.task.allowed_files,
            self.task.public_suite_id,
            self.runtime.readable_files or self.task.allowed_files,
        )
        self.budget.reserve_tool(action.tool_name)
        if action.tool_name in SUB_TOOLS:
            return "Delegated role completed", self._sub(action, code_hash), None
        if action.tool_name == ToolName.READ_FILE:
            path = str(action.arguments["path"])
            return "File read", {"path": path, "content": self._read(path)}, None
        if action.tool_name == ToolName.APPLY_PATCH:
            new_hash = self.runtime.backend.apply_patch(
                str(action.arguments["path"]), str(action.arguments["patch"]), code_hash
            )
            return "Patch applied", {"code_hash": new_hash}, None
        if action.tool_name == ToolName.RUN_PUBLIC_TESTS:
            feedback = self.runtime.backend.run_public_tests_limited(
                str(action.arguments["test_suite_id"]), self.budget.remaining_seconds()
            )
            if feedback.code_hash is None:
                raise BackendError(
                    ErrorCode.INFRA_ERROR, "executor cannot bind feedback to a source hash"
                )
            if feedback.code_hash != code_hash or self.runtime.backend.code_hash() != code_hash:
                raise BackendError(ErrorCode.INFRA_ERROR, "public test source hash mismatch")
            error = None if feedback.status == "SUCCESS" else ErrorCode(feedback.status)
            if feedback.data.get("diagnostic_only") and error is None:
                error = ErrorCode.INFRA_ERROR
            return feedback.summary, feedback.data, error
        if action.tool_name == ToolName.SUBMIT:
            snapshot_id = f"{self.episode_id}-submitted"
            self.final_snapshot_id = self.runtime.backend.submit(snapshot_id)
            return (
                "Candidate submitted for independent grading",
                {"snapshot_id": self.final_snapshot_id},
                None,
            )
        raise InvalidAction("unsupported tool")

    def _loop(self, pause_after_steps: int | None) -> EpisodeRecord:
        while True:
            action_event = None
            started = monotonic()
            try:
                self.budget.begin_main()
                self._emit("step_intent", main_step=self.budget.main_steps - 1)
                code_hash = self.runtime.backend.code_hash()
                action, response, visible, role = self._next_action(code_hash)
                action_event = self._emit(
                    "action",
                    **self._identity(role, code_hash),
                    **(
                        getattr(self.runtime.main_client, "sft_identity", {})
                        if role == Role.MAIN and response and response.main_generation
                        else {}
                    ),
                    action=action.model_dump(mode="json"),
                    visible_observation_ids=visible,
                    main_generation=response.main_generation.model_dump(mode="json")
                    if response and response.main_generation
                    else None,
                )
                try:
                    summary, data, error = self._execute(action, code_hash)
                    self.budget.check_time()
                except PermissionError as exc:
                    summary, data, error = str(exc), {}, ErrorCode.PERMISSION_DENIED
                except InvalidAction as exc:
                    summary, data, error = str(exc), {}, ErrorCode.INVALID_ACTION
                except BackendError as exc:
                    if exc.code not in (
                        ErrorCode.INVALID_ACTION,
                        ErrorCode.PERMISSION_DENIED,
                        ErrorCode.TOOL_ERROR,
                    ):
                        raise
                    summary, data, error = str(exc), {}, exc.code
                observation = Observation(
                    status="error" if error else "ok",
                    summary=summary,
                    code_hash=self.runtime.backend.code_hash(),
                    remaining_steps=self.budget.remaining_steps,
                    elapsed_ms=max(0, int((monotonic() - started) * 1000)),
                    data=data,
                    error_code=error,
                )
                event = self._emit(
                    "observation",
                    **self._identity(role, observation.code_hash),
                    action_id=action_event["event_id"],
                    observation=observation.model_dump(mode="json"),
                )
                action_event = None
                self.observations.append(observation)
                self.context.add(action.model_dump(mode="json"), observation, event["event_id"])
                self.fixed_position += 1
                self._emit("step_complete", main_step=action.main_step, budget=self.budget.dump())
                if action.tool_name == ToolName.SUBMIT and error is None:
                    return self._finish(ErrorCode.SUBMITTED)
                if error in (ErrorCode.INFRA_ERROR, ErrorCode.MODEL_ERROR):
                    return self._finish(error)
                self._save()
                if pause_after_steps is not None and self.budget.main_steps >= pause_after_steps:
                    raise EpisodePaused(self.episode_id)
            except EpisodePaused:
                raise
            except BudgetExceeded as exc:
                return self._abort(ErrorCode.BUDGET_EXHAUSTED, str(exc), action_event)
            except (InvalidAction, ValidationError) as exc:
                return self._abort(ErrorCode.INVALID_ACTION, type(exc).__name__, action_event)
            except BackendError as exc:
                return self._abort(exc.code, str(exc), action_event)
            except Exception as exc:
                # Provider exceptions may contain credentials. Only a safe type/code is logged.
                code = getattr(exc, "code", ErrorCode.MODEL_ERROR)
                if not isinstance(code, ErrorCode) or code == ErrorCode.SUBMITTED:
                    code = ErrorCode.MODEL_ERROR
                return self._abort(code, type(exc).__name__, action_event)

    def _abort(self, code: ErrorCode, message: str, action_event: dict | None) -> EpisodeRecord:
        self._emit(
            "host_error",
            error_code=code.value,
            error_type=message,
            action_id=action_event["event_id"] if action_event else None,
        )
        if action_event is not None:
            try:
                code_hash = self.runtime.backend.code_hash()
                obs = Observation(
                    status="error",
                    summary=code.value,
                    code_hash=code_hash,
                    remaining_steps=self.budget.remaining_steps,
                    elapsed_ms=0,
                    error_code=code,
                )
                event = self._emit(
                    "observation",
                    **self._identity(Role(action_event["role"]), code_hash),
                    action_id=action_event["event_id"],
                    observation=obs.model_dump(mode="json"),
                )
                self.observations.append(obs)
                self.context.add(action_event["action"], obs, event["event_id"])
            except (BackendError, OSError, ValueError):
                self._emit(
                    "unpaired_action",
                    action_id=action_event["event_id"],
                    reason="workspace hash unavailable",
                )
        return self._finish(code)

    def _finish(self, reason: ErrorCode) -> EpisodeRecord:
        self._emit("session_end", session_id=self.root_session_id, status=reason.value)
        # The terminal event carries the record without its own event ID to avoid circularity.
        record = EpisodeRecord(
            task_id=self.task.task_id,
            run_id=self.episode_id,
            episode_id=self.episode_id,
            root_session_id=self.root_session_id,
            group_id=self.group_id,
            policy_version=self.config.policy_version,
            model_revisions=self.model_revisions,
            event_ids=tuple(e["event_id"] for e in self.events.read(self.episode_id)),
            final_snapshot_id=self.final_snapshot_id,
            ended_by=reason,
            cost_usd=self.known_cost if self.cost_complete else None,
        )
        self._emit(
            "episode_end",
            task_id=self.task.task_id,
            status=reason.value,
            record=record.model_dump(mode="json"),
        )
        try:
            self._save(record)
        except (BackendError, OSError, ValueError) as exc:
            # The durable terminal record remains inspectable even when the workspace is lost.
            self._emit("checkpoint_unavailable", error_type=type(exc).__name__)
        return record

    def _save(self, record: EpisodeRecord | None = None) -> None:
        self.checkpoints.save(
            self.episode_id,
            {
                "task": self.task.model_dump(mode="json"),
                "config": self.config.model_dump(mode="json"),
                "episode_id": self.episode_id,
                "group_id": self.group_id,
                "root_session_id": self.root_session_id,
                "budget": self.budget.dump(),
                "history": self.context.history,
                "generations": [g.model_dump(mode="json") for g in self.generations],
                "observations": [o.model_dump(mode="json") for o in self.observations],
                "model_revisions": {r.value: v for r, v in self.model_revisions.items()},
                "backend": self.runtime.backend.export_state(),
                "workflow": self.runtime.workflow,
                "fixed_position": self.fixed_position,
                "fixed_patch": self.fixed_patch,
                "final_snapshot_id": self.final_snapshot_id,
                "synthetic": self.synthetic,
                "known_cost": self.known_cost,
                "cost_complete": self.cost_complete,
                "event_count": len(self.events.read(self.episode_id)),
                "runtime_fingerprint": self._runtime_fingerprint(),
                "record": record.model_dump(mode="json") if record else None,
            },
        )

    def resume_episode(
        self, episode_id: str, *, pause_after_steps: int | None = None
    ) -> EpisodeRecord:
        state = self.checkpoints.load(episode_id)
        if state["workflow"] != self.runtime.workflow:
            raise ValueError("resume workflow differs from checkpoint")
        if state["runtime_fingerprint"] != self._runtime_fingerprint():
            raise ValueError(
                "resume model, prompt or runtime configuration differs from checkpoint"
            )
        current = self.events.read(episode_id)
        if state["record"] is not None:
            if len(current) != state["event_count"]:
                raise ValueError("terminal checkpoint does not match the event log")
            self.runtime.backend.restore_state(state["backend"])
            return EpisodeRecord.model_validate(state["record"])
        self.task = TaskSpec.model_validate(state["task"])
        self.config = RunConfig.model_validate(state["config"])
        self.episode_id, self.group_id = episode_id, state["group_id"]
        self.root_session_id = state["root_session_id"]
        self.budget = BudgetState.restore(state["budget"])
        self.context = Context(
            self.task.public_view(), self.runtime.context_chars, state["history"]
        )
        self.generations = [MainGeneration.model_validate(g) for g in state["generations"]]
        self.observations = [Observation.model_validate(o) for o in state["observations"]]
        self.model_revisions = {Role(r): v for r, v in state["model_revisions"].items()}
        self.final_snapshot_id = state["final_snapshot_id"]
        self.fixed_position, self.fixed_patch = state["fixed_position"], state["fixed_patch"]
        self.synthetic = state["synthetic"]
        self.known_cost, self.cost_complete = state["known_cost"], state["cost_complete"]
        if self.synthetic != self._is_synthetic():
            raise ValueError("resume provenance differs from checkpoint")
        # An uncommitted external action is ambiguous. Preserve it and stop rather than replaying.
        if len(current) != state["event_count"]:
            self.checkpoints.save(
                f"{episode_id}-ambiguous",
                {
                    "backend": self.runtime.backend.export_state(),
                    "safe_checkpoint": state,
                    "event_count": len(current),
                },
            )
            self._emit(
                "host_error",
                error_code="INFRA_ERROR",
                error_type="uncommitted action; explicit reconciliation required",
            )
            return self._finish(ErrorCode.INFRA_ERROR)
        self.runtime.backend.restore_state(state["backend"])
        self._emit("episode_resumed", main_step=self.budget.main_steps)
        self._save()
        return self._loop(pause_after_steps)

    def trajectory(self, episode_id: str, *, for_grpo: bool = True) -> Trajectory:
        state = self.checkpoints.load(episode_id)
        if state["record"] is None or not state["group_id"]:
            raise ValueError("training export requires a terminal grouped episode")
        if state["synthetic"]:
            raise ValueError("synthetic episodes cannot be exported as real training trajectories")
        events = self.events.read(episode_id)
        main_requests = [e for e in events if e["kind"] == "model_request" and e["role"] == "main"]
        main_responses = [
            e for e in events if e["kind"] == "model_response" and e["role"] == "main"
        ]
        if any(e["kind"] == "model_error" and e["role"] == "main" for e in events) or len(
            main_requests
        ) != len(main_responses):
            raise ValueError("incomplete Main generation; cannot export a partial trajectory")
        if not main_responses or any(
            e["response"]["main_generation"] is None for e in main_responses
        ):
            raise ValueError("exact Main sampling data unavailable")
        logged = [e["response"]["main_generation"] for e in main_responses]
        if logged != state["generations"] or any(
            request["trace"]["main_step"] != generation["main_step"]
            for request, generation in zip(main_requests, logged, strict=True)
        ):
            raise ValueError("checkpoint sampling segments differ from actual model responses")
        if for_grpo and any(
            g["generation_params"].get("grpo_eligible") is False for g in state["generations"]
        ):
            raise ValueError("sampling configuration is not eligible for GRPO")
        return Trajectory(
            episode=EpisodeRecord.model_validate(state["record"]),
            initial_snapshot=state["task"]["initial_snapshot"],
            env_seed=state["config"]["seed"],
            main_generations=tuple(MainGeneration.model_validate(g) for g in state["generations"]),
            observations=tuple(Observation.model_validate(o) for o in state["observations"]),
        )


class InvalidAction(ValueError):
    """The model response cannot be executed as an allowed action."""
