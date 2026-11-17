"""Small adapter helpers; the public ModelClient protocol lives in contracts."""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from copatch_rl.contracts import Action, ErrorCode, Message, ToolName, TraceContext


class ModelCallError(RuntimeError):
    """A classified, safe error. Provider bodies and exception text are never copied."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        self.code = code
        super().__init__(message)


def check_limits(max_output_tokens: int, timeout: float) -> None:
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise ModelCallError(ErrorCode.BUDGET_EXHAUSTED, "No output token budget remains")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ModelCallError(ErrorCode.TIMEOUT, "No model call time remains")


def tool_schemas(tools: Sequence[ToolName]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name.value,
                "description": f"Request the host tool {name.value}",
                "parameters": Action.argument_schema(name),
            },
        }
        for name in tools
    ]


def parse_action(
    raw: str | Mapping[str, Any], tools: Sequence[ToolName], trace_ctx: TraceContext
) -> Action:
    """Accept exactly one JSON action, and derive its step exclusively from the host."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if not isinstance(data, dict) or set(data) - {"tool_name", "arguments", "main_step"}:
            raise ValueError("unexpected action fields")
        action = Action(
            tool_name=data["tool_name"],
            arguments=data["arguments"],
            main_step=trace_ctx.main_step,
        )
        if action.tool_name not in tools:
            raise ValueError("tool is not allowed")
        return action
    except (ValueError, TypeError, KeyError, ValidationError):
        raise ModelCallError(ErrorCode.INVALID_ACTION, "Model returned an invalid action") from None


def optional_action(
    raw: str | Mapping[str, Any], tools: Sequence[ToolName], trace_ctx: TraceContext
) -> Action | None:
    """Keep malformed Main generations observable for training and error accounting."""
    try:
        return parse_action(raw, tools, trace_ctx)
    except ModelCallError:
        return None


def public_messages(messages: Sequence[Message]) -> list[dict[str, str]]:
    # Contract v1 has no tool_call_id. Standalone tool observations therefore use
    # user messages, not invalid provider-native tool messages with invented IDs.
    return [
        {
            "role": "user" if message.role == "tool" else message.role,
            "content": (
                "[Public tool observation]\n" + message.content
                if message.role == "tool"
                else message.content
            ),
        }
        for message in messages
    ]
