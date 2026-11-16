"""Explicitly synthetic scripted client for offline integration tests and demos."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import Lock

from copatch_rl.contracts import (
    Action,
    ErrorCode,
    Message,
    ModelResponse,
    Role,
    RunConfig,
    ToolName,
    TraceContext,
)
from copatch_rl.models.base import ModelCallError, check_limits, optional_action


@dataclass(frozen=True)
class FakeRequest:
    role: Role
    messages: tuple[Message, ...]
    tools: tuple[ToolName, ...]
    config: RunConfig
    trace_ctx: TraceContext


class FakeClient:
    synthetic = True

    def __init__(
        self,
        scripts: Mapping[Role, Sequence[ModelResponse | Action | str | ModelCallError]],
        *,
        model_id: str = "synthetic-script",
    ) -> None:
        self._scripts = {Role(role): deque(items) for role, items in scripts.items()}
        self.model_id = model_id
        self.requests: list[FakeRequest] = []
        self._lock = Lock()

    def generate(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
    ) -> ModelResponse:
        return self.generate_limited(
            role, messages, tools, config, trace_ctx, max_output_tokens=4096, timeout=60
        )

    def generate_limited(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
        *,
        max_output_tokens: int,
        timeout: float,
    ) -> ModelResponse:
        check_limits(max_output_tokens, timeout)
        if tools and role not in {Role.MAIN, Role.CODER}:
            raise ModelCallError(ErrorCode.PERMISSION_DENIED, "Role cannot use host tools")
        with self._lock:
            self.requests.append(
                FakeRequest(
                    role,
                    tuple(message.model_copy(deep=True) for message in messages),
                    tuple(tools),
                    config.model_copy(deep=True),
                    trace_ctx.model_copy(deep=True),
                )
            )
            queue = self._scripts.get(role)
            if not queue:
                raise ModelCallError(ErrorCode.MODEL_ERROR, "Synthetic script exhausted")
            item = queue.popleft()
        if isinstance(item, ModelCallError):
            raise item
        if isinstance(item, ModelResponse):
            response = item.model_copy(deep=True)
        else:
            response = ModelResponse(
                requested_model=self.model_id,
                returned_model=self.model_id,
                text=item if isinstance(item, str) else "",
                raw_tool_call=item.model_dump(mode="json") if isinstance(item, Action) else None,
                action=item if isinstance(item, Action) else None,
                stop_reason="synthetic",
                elapsed_ms=0,
            )
        if response.usage and response.usage.output_tokens > max_output_tokens:
            raise ModelCallError(
                ErrorCode.BUDGET_EXHAUSTED, "Synthetic output exceeds token budget"
            )
        if (
            response.main_generation is not None
            and len(response.main_generation.generated_ids) > max_output_tokens
        ):
            raise ModelCallError(ErrorCode.BUDGET_EXHAUSTED, "Synthetic generation exceeds budget")
        if response.elapsed_ms > timeout * 1000:
            raise ModelCallError(ErrorCode.TIMEOUT, "Synthetic response exceeds deadline")
        if role == Role.MAIN or tools:
            raw = (
                response.action.model_dump(mode="json")
                if response.action is not None
                else response.text
            )
            response.action = optional_action(raw, tools, trace_ctx)
            if response.main_generation is not None:
                if role != Role.MAIN:
                    raise ModelCallError(
                        ErrorCode.PERMISSION_DENIED, "Only Main may emit training generations"
                    )
                response.main_generation.main_step = trace_ctx.main_step
        elif response.action is not None or response.main_generation is not None:
            raise ModelCallError(ErrorCode.PERMISSION_DENIED, "Sub response cannot issue actions")
        return response
