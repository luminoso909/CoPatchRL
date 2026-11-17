from types import SimpleNamespace

import pytest

from copatch_rl.contracts import GraderResult
from copatch_rl.harness.evaluation import convert_events, grader_status


def event(kind="action", **kwargs):
    return {
        "event_id": "a" if kind == "action" else "o",
        "kind": kind,
        "sequence": 1,
        "timestamp": 10.0,
        "episode_id": "e",
        "task_id": "t",
        "workspace_id": "w",
        "policy_version": "p",
        "initial_hash": "h",
        "role": "main",
        "code_hash": "h",
        "synthetic": False,
        "group_id": None,
        **kwargs,
    }


def test_event_view_flattens_exact_generation_and_keeps_full_log():
    generation = {
        "main_step": 0,
        "input_ids": [3, 4],
        "generated_ids": [1, 2],
        "old_logprobs": [-0.2, -1.4],
        "loss_mask": [True, False],
        "generation_params": {"temperature": 0.7},
    }
    action = event(main_generation=generation, visible_observation_ids=[])
    observation = event("observation", sequence=2, action_id="a")
    events = [{"kind": "episode_started"}, action, observation, {"kind": "checkpoint"}]
    rows = convert_events(events)
    assert len(events) == 4
    assert len(rows) == 2
    assert rows[0]["group_id"] == ""
    for key in ("input_ids", "generated_ids", "old_logprobs", "loss_mask"):
        assert rows[0][key] == generation[key]
        assert rows[0][key] is not generation[key]
    assert rows[1]["action_id"] == "a"
    assert "input_ids" not in rows[1]


def test_event_view_never_fabricates_missing_sampling():
    row = convert_events([event()])[0]
    assert "old_logprobs" not in row
    assert "loss_mask" not in row


@pytest.mark.parametrize(
    "overrides",
    [
        {"code_hash": None},
        {"synthetic": None},
        {"timestamp": float("nan")},
        {"sequence": True},
        {"visible_observation_ids": "o"},
        {
            "main_generation": {
                "main_step": 0,
                "input_ids": [1],
                "generated_ids": [2],
                "old_logprobs": [],
                "loss_mask": [True],
                "generation_params": {},
            }
        },
    ],
)
def test_invalid_event_view_rejected(overrides):
    with pytest.raises(ValueError):
        convert_events([event(**overrides)])


def test_nested_payload_and_observation_link_validation():
    flat = event()
    envelope_keys = ("event_id", "episode_id", "kind", "sequence", "timestamp")
    nested = {key: flat[key] for key in envelope_keys}
    nested["payload"] = {key: value for key, value in flat.items() if key not in envelope_keys}
    assert convert_events([nested]) == convert_events([flat])
    with pytest.raises(ValueError):
        convert_events([event("observation")])


def test_grader_status_wrapper_validates_identity():
    grader = SimpleNamespace(
        score=lambda snapshot, task: GraderResult(
            task_id=task, submitted_snapshot_id=snapshot, status="SUCCESS"
        )
    )
    assert grader_status(grader)("s", "t") == "SUCCESS"
    wrong = SimpleNamespace(
        score=lambda snapshot, task: GraderResult(
            task_id="other", submitted_snapshot_id=snapshot, status="SUCCESS"
        )
    )
    with pytest.raises(ValueError):
        grader_status(wrong)("s", "t")
