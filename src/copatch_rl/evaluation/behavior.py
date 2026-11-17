"""Project verified B event facts into content-free evaluation telemetry.

Call this after EventStore.read has verified checksums. Token totals include all
known responses; failed or uncertain provider attempts make the totals unknown.
No prompt, source text, private grade or provider body is returned.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping

from copatch_rl.contracts import Action, Role, ToolName


def summarize_events(events: Iterable[Mapping]) -> dict:
    """Summarize one ordered episode; incomplete evidence retains unknown totals."""
    rows = list(events)
    identities = [row.get("event_id") for row in rows]
    episodes = {row.get("episode_id") for row in rows}
    sequences = [row.get("sequence") for row in rows]
    if rows and (
        any(not isinstance(value, str) or not value for value in identities)
        or len(set(identities)) != len(rows)
        or len(episodes) != 1
        or any(not isinstance(value, str) or not value for value in episodes)
        or any(type(value) is not int or value < 0 for value in sequences)
        or sequences != list(range(len(rows)))
    ):
        raise ValueError("telemetry requires unique ordered events from one episode")

    calls = {role.value: 0 for role in Role}
    usage = {role: {"input_tokens": 0, "output_tokens": 0} for role in calls}
    unknown = Counter()
    pending: dict[tuple[str, str], Mapping] = {}
    generated: dict[tuple[str, int], bool] = {}
    actions: dict[str, Mapping] = {}
    rejected: set[tuple[str, int]] = set()
    tools = Counter()
    start = end = None
    last_public = None
    final_hash = None
    failed_public = False
    review_after_failure = replanning_after_failure = public_failures = 0
    public_test_wall = 0.0
    for row in rows:
        payload = row.get("payload", row)
        if not isinstance(payload, Mapping):
            raise ValueError("invalid event payload")
        kind = row.get("kind")
        timestamp = row.get("timestamp")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
            raise ValueError("event timestamp must be finite")
        if kind == "episode_start":
            if start is not None:
                raise ValueError("duplicate episode start")
            start = float(timestamp)
        elif kind == "episode_end":
            if end is not None:
                raise ValueError("duplicate episode end")
            end = float(timestamp)
        elif kind in {"model_request", "model_response", "model_error"}:
            role, session = payload.get("role"), payload.get("session_id")
            if role not in calls or not isinstance(session, str) or not session:
                raise ValueError("model event needs a known role and session")
            key = (role, session)
            if kind == "model_request":
                if key in pending:
                    raise ValueError("overlapping model requests in one role session")
                pending[key] = payload
                calls[role] += 1
                continue
            request = pending.pop(key, None)
            if request is None:
                raise ValueError("model result has no matching request")
            response = payload.get("response", {})
            tokens = response.get("usage") if isinstance(response, Mapping) else None
            known = isinstance(tokens, Mapping) and all(
                type(tokens.get(name)) is int and tokens[name] >= 0
                for name in ("input_tokens", "output_tokens")
            )
            if known:
                for name in usage[role]:
                    usage[role][name] += tokens[name]
            if (
                kind == "model_error"
                or not known
                or payload.get("provider", {}).get("usage_unknown", False)
            ):
                unknown[role] += 1
            if kind == "model_response" and request.get("tools"):
                step = request.get("trace", {}).get("main_step")
                if type(step) is not int or (role, step) in generated:
                    raise ValueError("controller decision step is missing or duplicated")
                try:
                    action = Action.model_validate(response.get("action"))
                    valid = action.main_step == step and action.tool_name in request["tools"]
                except (ValueError, TypeError):
                    valid = False
                generated[role, step] = valid
        elif kind == "action":
            action = Action.model_validate(payload.get("action"))
            actions[row["event_id"]] = payload
            tools[action.tool_name.value] += 1
            if failed_public:
                review_after_failure += action.tool_name == ToolName.CALL_REVIEWER
                replanning_after_failure += action.tool_name == ToolName.CALL_PLANNER
            if action.tool_name == ToolName.SUBMIT:
                final_hash = payload.get("code_hash")
        elif kind == "observation":
            preceding = actions.get(payload.get("action_id"))
            observation = payload.get("observation", {})
            if preceding is None or not isinstance(observation, Mapping):
                raise ValueError("observation has no matching action")
            action = preceding["action"]
            if observation.get("error_code") in {"INVALID_ACTION", "PERMISSION_DENIED"}:
                rejected.add((preceding.get("role"), action["main_step"]))
            if action["tool_name"] == ToolName.RUN_PUBLIC_TESTS:
                elapsed = observation.get("elapsed_ms")
                if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                    public_test_wall += elapsed / 1000
                data = observation.get("data", {})
                passed = None
                if not data.get("diagnostic_only", False):
                    if observation.get("status") == "ok":
                        passed = True
                    elif observation.get("error_code") in {
                        "TEST_FAILED",
                        "INVALID_CODE",
                        "TIMEOUT",
                    }:
                        passed = False
                last_public = (payload.get("code_hash"), passed)
                failed_public = passed is False
                public_failures += failed_public

    for role, _ in pending:
        unknown[role] += 1
    complete = start is not None and end is not None
    known_input = sum(value["input_tokens"] for value in usage.values())
    known_output = sum(value["output_tokens"] for value in usage.values())
    valid = sum(accepted and key not in rejected for key, accepted in generated.items())
    return {
        "complete": complete,
        "role_calls": calls,
        "role_tokens": {
            role: {
                **value,
                "unknown_usage_calls": unknown[role],
                "complete": complete and unknown[role] == 0,
            }
            for role, value in usage.items()
        },
        "input_tokens": known_input if complete and not unknown else None,
        "output_tokens": known_output if complete and not unknown else None,
        "known_input_tokens": known_input,
        "known_output_tokens": known_output,
        "unknown_usage_calls": sum(unknown.values()),
        "valid_actions": valid,
        "total_actions": len(generated),
        "tool_validity": valid / len(generated) if generated else None,
        "tool_calls": dict(tools),
        "public_test_failures": public_failures,
        "review_after_failure": review_after_failure,
        "replanning_after_failure": replanning_after_failure,
        "public_pass": last_public[1]
        if last_public is not None and final_hash is not None and last_public[0] == final_hash
        else None,
        "wall_seconds": end - start if complete and end >= start else None,
        "public_test_wall_seconds": public_test_wall,
        "container_cpu_seconds": None,
        "training_gpu_seconds": None,
    }
