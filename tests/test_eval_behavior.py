"""Telemetry is derived from recorded events, without exporting their contents."""

import pytest

from copatch_rl.evaluation.behavior import summarize_events


def event(kind, **payload):
    return {"kind": kind, **payload}


def history(*rows):
    return [
        {"event_id": f"e{i}", "episode_id": "ep", "sequence": i, "timestamp": i, **row}
        for i, row in enumerate(rows)
    ]


def request(role="main", step=0, tools=("submit",)):
    return event(
        "model_request",
        role=role,
        session_id=role,
        trace={"main_step": step},
        tools=tools,
        messages=[{"content": "PRIVATE_SENTINEL"}],
    )


def response(role="main", step=0, *, unknown=False):
    return event(
        "model_response",
        role=role,
        session_id=role,
        provider={"usage_unknown": unknown},
        response={
            "usage": {"input_tokens": 7, "output_tokens": 3},
            "text": "PRIVATE_SENTINEL",
            "action": {"tool_name": "submit", "arguments": {"reason": "done"}, "main_step": step},
        },
    )


def test_counts_attempts_and_unknown_retry_usage_without_exporting_content():
    rows = history(
        event("episode_start"),
        request(),
        response(),
        request("coder", tools=()),
        response("coder", unknown=True),
        event("episode_end"),
    )
    summary = summarize_events(rows)
    assert summary["role_calls"] == {"main": 1, "planner": 0, "coder": 1, "reviewer": 0}
    assert summary["input_tokens"] is None and summary["output_tokens"] is None
    assert summary["known_input_tokens"] == 14 and summary["known_output_tokens"] == 6
    assert summary["unknown_usage_calls"] == 1
    assert summary["total_actions"] == summary["valid_actions"] == 1
    assert summary["wall_seconds"] == 5
    assert "PRIVATE_SENTINEL" not in repr(summary)


def test_errors_and_interrupted_calls_cannot_be_reported_as_zero_usage():
    rows = history(
        event("episode_start"),
        request(),
        event("model_error", role="main", session_id="main"),
        request("coder", tools=()),
        event("episode_end"),
    )
    summary = summarize_events(rows)
    assert summary["unknown_usage_calls"] == 2
    assert summary["input_tokens"] is None
    assert summary["total_actions"] == 0 and summary["tool_validity"] is None
    assert summarize_events(rows[:-1])["wall_seconds"] is None


def test_malformed_controller_action_stays_in_denominator():
    invalid = response()
    invalid["response"]["action"] = None
    summary = summarize_events(
        history(event("episode_start"), request(), invalid, event("episode_end"))
    )
    assert summary["total_actions"] == 1 and summary["valid_actions"] == 0
    assert summary["tool_validity"] == 0


def test_scope_rejection_is_not_a_valid_action():
    rows = history(
        event("episode_start"),
        request(),
        response(),
        event("action", role="main", action=response()["response"]["action"]),
        event(
            "observation",
            action_id="e3",
            observation={"status": "error", "error_code": "PERMISSION_DENIED"},
        ),
        event("episode_end"),
    )
    assert summarize_events(rows)["valid_actions"] == 0


def test_public_result_must_belong_to_final_code_and_diagnostic_stays_unknown():
    test_action = {
        "tool_name": "run_public_tests",
        "arguments": {"test_suite_id": "public"},
        "main_step": 0,
    }
    rows = history(
        event("episode_start"),
        event("action", role="main", action=test_action),
        event(
            "observation",
            action_id="e1",
            code_hash="code-a",
            observation={"status": "ok", "elapsed_ms": 250, "data": {}},
        ),
        event("action", role="main", code_hash="code-a", action=response()["response"]["action"]),
        event("episode_end"),
    )
    assert summarize_events(rows)["public_pass"] is True
    assert summarize_events(rows)["public_test_wall_seconds"] == 0.25
    rows[3]["code_hash"] = "code-b"
    assert summarize_events(rows)["public_pass"] is None
    rows[3]["code_hash"] = "code-a"
    rows[2]["observation"]["data"] = {"diagnostic_only": True}
    assert summarize_events(rows)["public_pass"] is None


def test_duplicate_or_mixed_episode_events_are_rejected():
    rows = history(event("episode_start"), event("episode_end"))
    with pytest.raises(ValueError, match="ordered"):
        summarize_events([*rows, rows[0]])
    rows[1]["episode_id"] = "other"
    with pytest.raises(ValueError, match="one episode"):
        summarize_events(rows)


def test_empty_history_reports_unknown_totals():
    summary = summarize_events([])
    assert summary["input_tokens"] is None
    assert summary["wall_seconds"] is None
    assert not summary["complete"]
